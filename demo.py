"""Run both AMS-GSA attention levels on synthetic inputs with `python demo.py`."""

import torch
from torch import nn

from ams_gsa import (
    HeightCrossGSAAttention,
    HeightGSAAttention,
    attention_prefix_mask,
    set_ams_gsa_evaluation_stage,
    set_ams_gsa_stage,
    stage_budgets,
)


@torch.no_grad()
def main():
    torch.manual_seed(0)
    hh = HeightGSAAttention()
    rh = HeightCrossGSAAttention()
    attention = nn.ModuleList([hh, rh]).eval()
    to_context = nn.Sequential(nn.Linear(128, 64), nn.ReLU())

    # Two samples, three pedestrian slots each, and one retained dummy slot
    # for the sample with no visible pedestrians.
    human = torch.randn(2, 3, 64)
    ego = torch.randn(2, 1, 64)
    human_pos = torch.tensor([[[0.8, 0.0], [1.7, 0.5], [15.0, 15.0]],
                              [[15.0, 15.0], [15.0, 15.0], [15.0, 15.0]]])
    human_vel = torch.tensor([[[-0.4, 0.0], [0.2, 0.1], [15.0, 15.0]],
                              [[15.0, 15.0], [15.0, 15.0], [15.0, 15.0]]])
    robot_pos = torch.zeros(2, 1, 2)
    robot_vel = torch.tensor([[[0.5, 0.0]], [[0.0, 0.0]]])
    mask = attention_prefix_mask(torch.tensor([2, 0]), capacity=3)

    num_envs = 16
    budgets = stage_budgets(total_steps=200_000_000, num_envs=num_envs)
    first_output = None
    for stage, vector_steps in enumerate(budgets):
        set_ams_gsa_stage(attention, stage)
        hh_features = hh(human, human_pos, human_vel, attn_mask=mask)
        rh_features = rh(ego, to_context(hh_features), robot_pos, human_pos,
                         robot_vel, human_vel, attn_mask=mask)
        print(f"Stage {stage + 1} ({vector_steps * num_envs:,} environment steps)")
        print(f"  HH beta {hh.geo_prior_gen.beta[0].item():.3f} to {hh.geo_prior_gen.beta[-1].item():.3f}")
        print(f"  RH beta {rh.geo_prior_gen.beta.item():.3f}")
        print(f"  Output shapes HH {tuple(hh_features.shape)}, RH {tuple(rh_features.shape)}")
        if first_output is None:
            first_output = rh_features
        else:
            change = (rh_features - first_output).abs().max().item()
            print(f"  Largest RH output change from stage 1: {change:.3e}")

    set_ams_gsa_evaluation_stage(attention)
    print(f"Evaluation uses stage {rh.geo_prior_gen.stage_index + 1}.")


if __name__ == "__main__":
    main()
