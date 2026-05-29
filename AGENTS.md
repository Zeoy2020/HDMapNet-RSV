# Project Instructions

## Scope

These instructions apply to the whole `HDMapNet-RSV` repository.

## CodeGraph

- Local CodeGraph data may exist in `.codegraph/`.
- Treat `.codegraph/` as local agent metadata. Do not commit it.
- Before modifying RSV-related code, inspect the relevant symbols and call paths directly in the repository, especially:
  - `model/rsv.py`
  - `model/pointpillar.py`
  - `data/dataset.py`
  - `train.py`
  - `evaluate.py`
  - `scripts/debug_rsv.py`

## Branch

- The remote integration branch for this repository is `main`.
- Check the current branch before committing or pushing.
- Do not switch branches, rebase, or rewrite history unless the user explicitly asks for it.

## Change Approval

- Before editing code or configuration files, explain clearly:
  - what will be changed
  - how it will be changed
  - why the change is needed
- Do not modify unrelated files.
- Do not overwrite or revert user changes unless the user explicitly asks for that.

## Environment

- Use the conda environment `HDMapNet` for Python commands:
  ```bash
  conda run -n HDMapNet python ...
  ```
- Run commands from:
  ```bash
  /data/home/zhouyi/project/HDMapNet
  ```
- NuScenes data is expected under the local `dataset/` root unless the user provides another `--dataroot`.
- Local data roots and generated outputs must not be committed.

## RSV Workflow

- RSV code in this repository is a HDMapNet adaptation, not a direct OpenPCDet detector port.
- Keep the RSV math aligned with:
  ```bash
  /data/home/zhouyi/project/RadialScalingVoxelization
  ```
- Main RSV integration points:
  - `model/rsv.py` implements scaling, forward warp, inverse warp, warped bounds, and grid sampling helpers.
  - `model/pointpillar.py` applies RSV to LiDAR points before pillarization.
  - `data/dataset.py` warps semantic labels to the RSV grid and preserves original-grid labels for evaluation.
  - `evaluate.py` remaps RSV logits back to the original BEV grid before IoU evaluation.
- Preserve HDMapNet-specific grid divisibility requirements when aligning bounds with the RSV reference implementation.

## Verification

- For lightweight RSV checks, use:
  ```bash
  conda run -n HDMapNet python scripts/debug_rsv.py --dataroot dataset/nuScenes
  ```
- For targeted math checks, prefer small `python -c` commands in the `HDMapNet` environment.
- Before pushing, run at least a syntax or smoke check for files changed in the current task when feasible.

## Git Hygiene

- Commit only source code, scripts, docs, and small configuration files.
- Do not commit:
  - `.codegraph/`
  - `dataset/`
  - `.downloads/`
  - `runs/`, `output/`, `outputs/`, `logs/`, `wandb/`, `tensorboard/`
  - checkpoints, model weights, and generated archives
- Before pushing, inspect:
  ```bash
  git status --short
  git diff --stat
  ```
