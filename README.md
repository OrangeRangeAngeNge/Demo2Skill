<div align="center">

# Demo2Skill

### Equipping Robot-Use Agents with Dexterous Skills through Demonstration and Simulation

[Project Page](https://orangerangeangenge.github.io/Demo2Skill/) &nbsp;|&nbsp; [arXiv](https://arxiv.org/abs/2611.39453)

![Demo2Skill teaser](assets/teaser.png)

</div>

**Demo2Skill** turns a single human manipulation demonstration video into a physics-verified 3D simulation scene and full dexterous robot hand manipulation trajectory.

## Demonstrations

End-to-end results from a single monocular human video: articulated Real2Sim reconstruction and dexterous manipulation in MuJoCo, rendered in Blender with Sharpa Wave hands.

### 1. Bimanual Piano Playing

*Audio in the simulation video is synthesized directly from the simulated MuJoCo piano key motions, with no original soundtrack mixed in.*

| Human Demonstration | Demo2Skill Simulation |
| :---: | :---: |
| ![Piano Human Demo](assets/demos/piano_source.gif) | ![Piano Simulation](assets/demos/piano_sim_blender.gif) |
| [Watch MP4 with audio](assets/demos/piano_source.mp4) | [Watch MP4 with simulated audio](assets/demos/piano_sim_blender.mp4) |

### 2. Folding a Laptop Stand

*Reconstructs the articulated folding stand and executes bimanual folding in MuJoCo.*

| Human Demonstration | Demo2Skill Simulation |
| :---: | :---: |
| ![Folding Stand Human Demo](assets/demos/stand_source.gif) | ![Folding Stand Simulation](assets/demos/stand_sim_blender.gif) |
| [Watch MP4](assets/demos/stand_source.mp4) | [Watch MP4](assets/demos/stand_sim_blender.mp4) |

## Runtime Breakdown

Measured wall-clock times on a single RTX 4090 D GPU:

| Task | VGGT Grounding | Real2Sim Reconstruction | Hand Scale & Scene Assembly | **Reconstruction Subtotal** | Execution & Trajectory Export | **Total** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Piano Playing** | `2.8 min` | `35.8 min` | `6.6 s` | **`35.9 min`** | `5 h 58 min` | **`6 h 34 min`** |
| **Folding Laptop Stand** | `48 s` | `26.4 min` | `1.8 min` | **`28.2 min`** | `3 h 28 min` | **`3 h 56 min`** |

## Pipeline Overview

```text
Input RGB Video
  ├── 1. Freeform Real2Sim (reconstruction_pipeline/run.py)
  │     VGGT geometric grounding -> Blender PBR & articulated modeling -> MuJoCo 4 mechanism verification
  │     -> Handoff (general_scene.json + camera_track.json + preserved MuJoCo physics options)
  ├── 2. MANO Hand Scale Grounding (ego2skill.reconstruction.hand_scale)
  │     Deterministic numerical fixed-MANO contact fitting (fixed_mano_numeric_contact) -> global metric scale
  ├── 3. Robot Scene Assembly (ego2skill.reconstruction.robot_scene & stage.py)
  │     Assembles dexterous hand (Sharpa Wave, mesh or capsule collision) with isolated assets & preserved physics
  ├── 4. Orchestration & Hand Tracking (ego2skill.orchestration)
  │     Episode segmentation + world-space HaWoR 3D hand tracking + deterministic world-space IK draft
  └── 5. Execution & Verified Trajectory Export (ego2skill.execution)
        Single-session MuJoCo rollout refinement, penetration/replay/goal checks, and trajectory export
```

## Quick Start

### 1. Install Dependencies

```bash
pip install -e .
```

External runtime dependencies (configure via environment variables or `config/llm.example.json`):
- **MuJoCo**: `3.13.0` (`>= 3.2`) for main execution, plus optional separate **MuJoCo 4** (`4.0.1`, via `DEMO2SKILL_MUJOCO4_PYTHON`) for reconstruction mechanism verification
- **Blender**: `5.1.2` (`>= 4.x / 5.x`, via `DEMO2SKILL_BLENDER_BIN` or `blender` on `PATH`)
- **VGGT**: point-cloud & camera grounding (via `DEMO2SKILL_VGGT_ROOT`, `DEMO2SKILL_VGGT_CHECKPOINT`, `DEMO2SKILL_VGGT_PYTHON`)
- **HaWoR & MANO**: 3D hand tracking & MANO metric scale grounding (via `HAWOR_NATIVE_ROOT`, `HAWOR_NATIVE_PYTHON`, `DEMO2SKILL_MANO_DIR`); default MANO size prior is bundled at `assets/human_hand_reference.json`
- **Sharpa Wave Robot Hand Assets**: official Apache-2.0 [Sharpa Wave MJCF](https://github.com/google-deepmind/mujoco_menagerie/tree/main/sharpa_wave) placed under `third_party/sharpa_wave` (or pointed to by `DEMO2SKILL_ASSETS_DIR`). `--hand-collision mesh` automatically runs CoACD convex decomposition directly on these official Sharpa Wave STL meshes (requires `coacd`)
- **Codex CLI**: `0.170.0` (`codex` on `PATH` or configured in `llm.json`). Published results used `gpt-6.2-sol` with `reasoning_effort: "high"` for both reconstruction (`rounds: 1`, `timeout_seconds: 14400`) and execution (default `--max-trials 0`: unlimited physics rollouts, 6 outer review rounds per episode)

### 2. Configure Runtime

Copy and edit the example config:

```bash
cp config/llm.example.json config/llm.local.json
```

Set your model name, isolated `codex.home`, and external tool/asset paths in `config/llm.local.json`. Do not commit credentials or local runtime configs.

### 3. Run End-to-End Pipeline

```bash
source scripts/env.sh
python -u -m ego2skill.pipeline /path/to/demo.mp4 \
  --output /path/to/run_output \
  --llm-config config/llm.local.json \
  --hand-collision mesh \
  --hand-tracker hawor
```

Useful options:
- `--reconstruct-only`: Run Real2Sim reconstruction + MANO scale grounding + robot scene assembly only.
- `--reuse-reconstruction <dir> --reuse-assets <manifest.json>`: Reuse and cleanly isolate previously reconstructed assets into a fresh run directory without cross-run path leaks.
- `--max-trials 0`: Physics rollout budget per episode (`0` = unlimited, default).

### 4. Standalone Real2Sim Reconstruction

```bash
python scripts/reconstruct.py \
  --video /path/to/demo.mp4 \
  --output /path/to/recon_output \
  --handoff
```

## Self-Accumulating Skill Libraries

Both `reconstruction_pipeline/skills/` and `skills/` start empty in this release. As you run tasks, the pipeline automatically indexes and accumulates reusable modeling and manipulation skills locally without storing scene-specific assets, dimensions, or credentials.

## Directory Layout

- `src/ego2skill/`: Core Python package (`pipeline.py`, `reconstruction/`, `orchestration/`, `execution/`, `skills/`, `common/`, `tools/`).
- `reconstruction_pipeline/`: Freeform VGGT + Blender + MuJoCo 4 Real2Sim runner, prompts, grounding tools, and empty skill library.
- `assets/`: Demo videos/GIFs (`assets/demos/`) and the default MANO hand scale reference (`assets/human_hand_reference.json`).
- `config/`: Example configuration template (`llm.example.json`).
- `scripts/`: Environment setup (`env.sh`), standalone reconstruction entry (`reconstruct.py`), and MuJoCo 4 helper (`run_mujoco4.sh`).
- `skills/`: Empty manipulation skill library scaffold (populated locally as you run tasks).

## TODO

- [ ] **Support Video + Prompt input**: Add an optional outer intent-routing layer (`--user-prompt`) that parses a natural-language instruction alongside the input video into scoped temporal clipping bounds, reconstruction focus/constraints (e.g., foreground-only or specific mechanism attention), and execution/acceptance criteria without altering core output contracts.

## Citation

If you find Demo2Skill useful, please cite our paper:

```bibtex
@misc{xiao2026demo2skillequippingrobouseagents,
      title={Demo2Skill: Equipping Robo-Use Agents with Dexterous Skills through Demonstration and Simulation},
      author={Zijian Xiao and Jinkun Hao and Yibin Liu and Zipeng Ye and Zilin Zhou and Zihan Gao and Yuchen Xie and Ran Yi},
      year={2026},
      eprint={2611.39453},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2611.39453},
}
```
