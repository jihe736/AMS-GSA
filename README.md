# AMS-GSA

This repository contains the core PyTorch implementation of AMS-GSA. It includes pedestrian-to-pedestrian self-attention and robot-to-pedestrian cross-attention, with geometric logit modulation, adaptive gating, and stage-wise annealing.

## Quick start

```bash
python -m pip install -r requirements.txt
python -B demo.py
```

The demo uses synthetic inputs to show the attention outputs, the modulation coefficients at each stage, and the stage selected for evaluation.

## Code

- `ams_gsa/attention.py` implements both attention levels, geometric bias, adaptive gating, and stage selection.
- `ams_gsa/schedule.py` allocates environment steps across the annealing stages.
- `demo.py` shows how to run the core modules together.
