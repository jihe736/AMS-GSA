"""Two-level geometric logit modulation for encoded pedestrian and robot features."""

from operator import index
from typing import Optional

import torch
from torch import nn


def attention_prefix_mask(lengths: torch.Tensor, capacity: int) -> torch.Tensor:
    """Return a [batch, capacity] mask for distance-sorted tokens.

    A zero-visible row keeps its first slot as a dummy token. The caller
    supplies the padded features and kinematics for that slot.
    """
    if capacity < 1:
        raise ValueError("Pedestrian capacity must be positive")
    lengths = lengths.reshape(-1, 1).clamp_min(1)
    return torch.arange(capacity, device=lengths.device) < lengths


class AdaptiveGeometricGating(nn.Module):
    """Predict one scalar gate per sample from its valid pedestrian features."""

    def __init__(self, input_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, features: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if mask is None:
            context = features.mean(dim=1)
        else:
            valid = mask.to(dtype=features.dtype, device=features.device).unsqueeze(-1)
            context = (features * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        return self.gate_net(context).view(-1, 1, 1, 1)


class HeightGeoPriorGen(nn.Module):
    """Compute bounded relative-motion geometry and hold the current beta."""

    HH_SCALES = (1.0, 1.0, 1.0, 2.5, 2.5, 2.5, 5.0, 5.0)
    RH_SCALE = 2.5
    HH_BETA_RANGES = ((0.992, 0.999), (0.985, 0.999), (0.950, 0.990))
    RH_BETAS = (0.992, 0.985, 0.950)

    def __init__(
        self,
        num_heads: int = 8,
        interaction_type: str = "HH",
        *,
        stagewise: bool = True,
        use_prior: bool = True,
    ):
        super().__init__()
        if interaction_type not in {"HH", "RH"}:
            raise ValueError(f"Unsupported interaction type: {interaction_type}")
        if num_heads < 1:
            raise ValueError("num_heads must be positive")
        self.interaction_type = interaction_type
        self.num_heads = num_heads
        self.stagewise_enabled = stagewise
        self.prior_enabled = use_prior

        if interaction_type == "RH" or num_heads == 1:
            scales = (self.RH_SCALE,) * num_heads
        elif num_heads == len(self.HH_SCALES):
            scales = self.HH_SCALES
        else:
            scales = torch.linspace(1.0, 5.0, num_heads).tolist()
        self.register_buffer("d0_scales", torch.tensor(scales, dtype=torch.float32))
        self.register_buffer("beta", torch.ones(num_heads, dtype=torch.float32))
        self.set_stage(0)

    def set_stage(self, stage_index: int) -> None:
        """Select a zero-based training stage. Fixed priors retain stage 0."""
        stage_index = index(stage_index)
        if stage_index not in range(len(self.HH_BETA_RANGES)):
            raise ValueError(f"Invalid AMS-GSA stage index: {stage_index}")
        self.stage_index = stage_index if self.stagewise_enabled else 0
        if not self.prior_enabled:
            self.beta.fill_(1.0)
        elif self.interaction_type == "HH":
            start, end = self.HH_BETA_RANGES[self.stage_index]
            self.beta.copy_(torch.linspace(start, end, self.num_heads,
                                           device=self.beta.device, dtype=self.beta.dtype))
        else:
            self.beta.fill_(self.RH_BETAS[self.stage_index])

    def _bounded_geometry(self, rel_pos: torch.Tensor, rel_vel: Optional[torch.Tensor]) -> torch.Tensor:
        distance = torch.linalg.vector_norm(rel_pos, dim=-1)
        if rel_vel is None:
            radial_motion = torch.zeros_like(distance)
        else:
            radial_motion = (rel_pos * rel_vel).sum(dim=-1) / (distance + 1e-6)
            radial_motion = radial_motion.clamp(-5.0, 5.0)
        scales = self.d0_scales.view(-1, *([1] * distance.ndim))
        geometry = distance.unsqueeze(0) / scales + 0.3 * radial_motion.unsqueeze(0)
        return geometry.clamp(0.0, 5.0)

    def forward(self, positions: torch.Tensor, velocities: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Return HH geometry in [heads, batch, pedestrians, pedestrians] order."""
        rel_pos = positions.unsqueeze(1) - positions.unsqueeze(2)
        rel_vel = None if velocities is None else velocities.unsqueeze(1) - velocities.unsqueeze(2)
        return self._bounded_geometry(rel_pos, rel_vel)

    def compute_robot_human_prior(
        self,
        robot_pos: torch.Tensor,
        human_pos: torch.Tensor,
        robot_vel: Optional[torch.Tensor] = None,
        human_vel: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return RH geometry in [heads, batch, pedestrians] order."""
        rel_pos = human_pos - robot_pos
        rel_vel = None
        if robot_vel is not None and human_vel is not None:
            rel_vel = human_vel - robot_vel
        return self._bounded_geometry(rel_pos, rel_vel)


def _modulated_softmax(logits, geometry, beta, alpha, mask):
    logits = logits + alpha * beta.log().view(1, -1, 1, 1) * geometry
    if mask is not None:
        valid = mask.to(device=logits.device, dtype=torch.bool)
        # Use the paper's finite sentinel where the logit dtype can represent it.
        mask_bias = max(-1e9, torch.finfo(logits.dtype).min)
        logits = logits.masked_fill(~valid[:, None, None, :], mask_bias)
    return torch.softmax(logits, dim=-1)


class HeightGSAAttention(nn.Module):
    """Level 1 self-attention over encoded pedestrian tokens.

    Features have shape [B, N, input_dim]. Positions and velocities have
    shape [B, N, 2] in a shared planar frame. A supplied mask has shape
    [B, N] and must retain at least one token per row. Output is [B, N, embed_dim].
    """

    def __init__(self, embed_dim: int = 128, num_heads: int = 8, *, input_dim: int = 64,
                 use_gate: bool = True, stagewise: bool = True, use_prior: bool = True):
        super().__init__()
        if num_heads < 1 or embed_dim < 1 or embed_dim % num_heads:
            raise ValueError("embed_dim must be positive and divisible by num_heads")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scaling = self.head_dim ** -0.5

        self.q_proj = nn.Linear(input_dim, embed_dim)
        self.k_proj = nn.Linear(input_dim, embed_dim)
        self.v_proj = nn.Linear(input_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.geo_prior_gen = HeightGeoPriorGen(num_heads, "HH", stagewise=stagewise, use_prior=use_prior)
        self.gating_module = AdaptiveGeometricGating(input_dim) if use_gate else None
        for layer in (self.q_proj, self.k_proj, self.v_proj):
            nn.init.xavier_normal_(layer.weight, gain=2 ** -2.5)
            nn.init.zeros_(layer.bias)
        nn.init.xavier_normal_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: torch.Tensor, positions: torch.Tensor, velocities: Optional[torch.Tensor] = None,
                attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch, count, _ = x.shape
        q = self.q_proj(x).view(batch, count, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, count, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, count, self.num_heads, self.head_dim).transpose(1, 2)
        logits = torch.matmul(q, k.transpose(-2, -1)) * self.scaling
        geometry = self.geo_prior_gen(positions, velocities).permute(1, 0, 2, 3)
        alpha = (self.gating_module(x, attn_mask) if self.gating_module is not None
                 else x.new_ones(batch, 1, 1, 1))
        weights = _modulated_softmax(logits, geometry, self.geo_prior_gen.beta, alpha, attn_mask)
        output = torch.matmul(weights, v).transpose(1, 2).reshape(batch, count, self.embed_dim)
        return self.out_proj(output)


class HeightCrossGSAAttention(nn.Module):
    """Level 2 cross-attention from a robot token to pedestrian context.

    The robot and pedestrian features have shapes [B, 1, embed_dim] and
    [B, N, embed_dim]. Kinematics have shapes [B, 1, 2] and [B, N, 2] in
    the same frame. The [B, N] mask must retain at least one token per row.
    Output has shape [B, 1, embed_dim].
    """

    def __init__(self, embed_dim: int = 64, num_heads: int = 1, *, attention_size: int = 128,
                 use_gate: bool = True, stagewise: bool = True, use_prior: bool = True):
        super().__init__()
        if num_heads < 1 or attention_size < 1 or attention_size % num_heads:
            raise ValueError("attention_size must be positive and divisible by num_heads")
        self.num_heads = num_heads
        self.attention_size = attention_size
        self.head_dim = attention_size // num_heads
        self.scaling = self.head_dim ** -0.5

        self.q_robot_proj = nn.Linear(embed_dim, attention_size)
        self.k_human_proj = nn.Linear(embed_dim, attention_size)
        self.v_human_proj = nn.Linear(embed_dim, attention_size)
        self.out_proj = nn.Linear(attention_size, embed_dim)
        self.geo_prior_gen = HeightGeoPriorGen(num_heads, "RH", stagewise=stagewise, use_prior=use_prior)
        self.gating_module = AdaptiveGeometricGating(embed_dim) if use_gate else None
        for layer in (self.q_robot_proj, self.k_human_proj, self.v_human_proj):
            nn.init.xavier_normal_(layer.weight, gain=2 ** -2.5)
            nn.init.zeros_(layer.bias)
        nn.init.xavier_normal_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, robot_features: torch.Tensor, human_features: torch.Tensor,
                robot_pos: torch.Tensor, human_pos: torch.Tensor,
                robot_vel: Optional[torch.Tensor] = None, human_vel: Optional[torch.Tensor] = None,
                attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch, count, _ = human_features.shape
        q = self.q_robot_proj(robot_features).view(batch, 1, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_human_proj(human_features).view(batch, count, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_human_proj(human_features).view(batch, count, self.num_heads, self.head_dim).transpose(1, 2)
        logits = torch.matmul(q, k.transpose(-2, -1)) * self.scaling
        geometry = self.geo_prior_gen.compute_robot_human_prior(
            robot_pos, human_pos, robot_vel, human_vel,
        ).permute(1, 0, 2).unsqueeze(2)
        alpha = (self.gating_module(human_features, attn_mask) if self.gating_module is not None
                 else human_features.new_ones(batch, 1, 1, 1))
        weights = _modulated_softmax(logits, geometry, self.geo_prior_gen.beta, alpha, attn_mask)
        output = torch.matmul(weights, v).transpose(1, 2).reshape(batch, 1, self.attention_size)
        return self.out_proj(output)


def set_ams_gsa_stage(module: nn.Module, stage_index: int) -> int:
    """Set both attention levels to the same stage and return the number updated."""
    updated = 0
    for child in module.modules():
        if isinstance(child, HeightGeoPriorGen):
            child.set_stage(stage_index)
            updated += 1
    return updated


def set_ams_gsa_evaluation_stage(module: nn.Module) -> int:
    """Select the final stage for annealed priors and the first for fixed priors."""
    return set_ams_gsa_stage(module, len(HeightGeoPriorGen.HH_BETA_RANGES) - 1)
