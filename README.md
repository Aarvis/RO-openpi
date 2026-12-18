# Origami policy training workflow

This fork extends OpenPI for numeric/image tactile conditioning, planner prefixes,
cubic/B-spline targets, direct action chunks, and mixed-speed Phase 3 training.
The original upstream README is preserved in docs/README_BEFORE_WORKFLOW.md.
Upstream ALOHA/LeHome/RL code is outside the Origami workflow and remains unchanged.

## What to prepare first

| Artifact | Producer | Consumer |
| --- | --- | --- |
| Episode arrays/videos | Dataset processor | Manifest/shard builders |
| Planner rollout arrays/index/markers, if enabled | RO-checkpoint-planner | Policy dataset and planner adapter |
| Planner adapter parameter NPZ | Planner adapter pretrainer | Composite policy weight loader |
| FTP JAX encoder parameters | RO-FTP-Tactile-Prefix-Encoder | Policy prefix encoder |
| Cubic spline NPZ/index, for spline recipes | RO-spline-constructor | Spline dataset loader |
| Manifests, shards, normalization assets | scripts/build_*, compute_* | Trainer and exported inference bundle |

## 1. Install the fork's environment

Use the Python requirement and lockfile in pyproject.toml/uv.lock. The checked-in
fork pins JAX/Flax/Orbax and transformers versions; do not replace them with arbitrary
latest versions. GPU training is intended for a compatible Linux/CUDA machine.

~~~text
uv sync
uv run python scripts/train.py --help
~~~

See the preserved upstream installation instructions for any additional model-specific
transformers replacement steps. Local CPU imports are not proof of GPU compatibility.

## 2. Choose the representation and recipe

See docs/CONFIG_REFERENCE.md for the registered Origami recipes.
Use pi05_origami_comp_action_spline for local coefficients/width logits;
pi05_origami_comp_action_chunk for explicit future commands; the bspline_points
recipe uses another packed representation. Phase 2 and Phase 3 inherit base settings.

Current source defaults are not historical launch records. Review model/data dimensions,
horizon/stride, weights, tactile paths, planner branch/history, masks, normalization,
frozen parameters, LR multipliers and train budget as one contract.

## 3A. Standard direct-chunk manifests and shards

~~~text
uv run python scripts/build_origami_comp_action_chunk_manifest.py --config-name pi05_origami_comp_action_chunk
uv run python scripts/verify_origami_comp_action_chunk_manifest.py --config-name pi05_origami_comp_action_chunk
uv run python scripts/build_origami_comp_action_chunk_shards.py --config-name pi05_origami_comp_action_chunk
uv run python scripts/compute_origami_comp_action_chunk_norm_stats.py --config-name pi05_origami_comp_action_chunk
~~~

Edit recipe paths before these commands. Confirm actual parser options in the script
reference. The configured dataset backend decides whether training consumes videos or
shards. Building one does not automatically switch the recipe to the other.
An H-command, stride-s target samples t, t+s, ..., t+(H-1)s. State-relative deltas
are anchored to the current measured state, not recursively accumulated differences.

## 3B. Spline manifests and normalization

After fitting/exporting the spline targets:

~~~text
uv run python scripts/build_origami_comp_action_spline_manifest.py --config-name pi05_origami_comp_action_spline
uv run python scripts/verify_origami_comp_action_spline_manifest.py --config-name pi05_origami_comp_action_spline
uv run python scripts/build_origami_comp_action_spline_shards.py --config-name pi05_origami_comp_action_spline
uv run python scripts/compute_origami_comp_action_spline_norm_stats.py --config-name pi05_origami_comp_action_spline
~~~

Verify coefficient/width normalization round trips and stored reconstruction with
the corresponding verify_* scripts before training. Never interpret packed spline
rows as a robot command sequence.

## 3C. Phase 3 mixed-speed build

Read [the full Phase 3 contract](docs/origami_phase3_mixed_speed_shards.md).

~~~text
uv run python scripts/build_origami_comp_action_chunk_manifest.py --config-name pi05_origami_comp_action_chunk_phase3_build
uv run python scripts/verify_origami_comp_action_chunk_phase3_manifest.py --config-name pi05_origami_comp_action_chunk_phase3_build
uv run python scripts/build_origami_comp_action_chunk_phase3_shards.py --config-name pi05_origami_comp_action_chunk_phase3_build --plan-only
uv run python scripts/build_origami_comp_action_chunk_phase3_shards.py --config-name pi05_origami_comp_action_chunk_phase3_build --num-workers 8
uv run python scripts/verify_origami_comp_action_chunk_phase3_shards.py --config-name pi05_origami_comp_action_chunk_phase3 --split all --mode full
~~~

Then run source-reconstruction, normalization-provenance and loader verifiers
documented in the Phase 3 guide. Do the large build on the intended build machine.
Training needs completed shards and normalization, not raw videos.

Phase 3 fixes H=25, varies source-action stride 1/2/3, and encodes speed in
"Fold paper into airplane. Speed: {speed}x." Planner values are zero and unavailable.
Configured episode coverage is 1.25/0.50/0.25; it is not an exact per-frame percentage.
Existing packages can retain unused stride-4/5 arrays.
Changing the speed mixture requires the explicit replan/verification workflow,
not simply editing a prompt. See report_origami_comp_action_chunk_phase3_training_plan.py
for realized logical counts and full batches per pass.

## 4. Train

~~~text
uv run python scripts/train.py pi05_origami_comp_action_chunk --exp-name "<EXPERIMENT>"
uv run python scripts/train.py pi05_origami_comp_action_chunk_phase3 --exp-name "<PHASE3_EXPERIMENT>"
~~~

Use --help for the selected Tyro recipe and overrides. The Phase 3 parent parameter
path contains placeholders in source; replace with the actual completed Phase 2
parameters before starting. Do not label the configured train-step limit as the
number of completed steps or assume two episode-equivalents equals two optimizer epochs.

Read log/validation/checkpoint cadence in the recipe. An interrupted run can have
logged steps beyond its most recent saved checkpoint.

## 5. Package the selected checkpoint for inference

Keep params, tokenizer, matching assets/normalizers, selected recipe and runtime
config together. The inference packages have their own workflow guides. Weights
hosted on Hugging Face must be linked to an explicit model repository/revision;
do not guess their ID from the local experiment name.

## Internal code map and experiment discipline

- models/pi0.py and pi0_config.py assemble the prefix and action expert.
- origami_planner_adapter.py and origami_ftp_tactile_prefix_encoder.py bridge inputs.
- origami_vla_dataset.py and shard loaders construct targets and masks.
- transforms.py applies state-relative and absolute conversions.
- origami_spline_losses.py and origami_bspline_point_losses.py evaluate curve targets.
- scripts provide builders, normalization, reconstruction and loader checks.

Record code commit, resolved config, dataset manifest, model revisions, split,
sample plan, normalization, parent checkpoint, GPU/batch settings and selected output
checkpoint for every experiment. Change one representation/horizon setting only
after verifying all dependent artifacts.

## How to use this guide

Run the workflow in order, not every Python file. All example paths in angle brackets
are placeholders. Run commands from this component's root unless stated otherwise.
Python commands with slash-separated relative paths work in PowerShell and a Unix shell.

- [Script/module reference](docs/SCRIPT_REFERENCE.md): source entry points, purpose, CLI arguments and top-level APIs.
- [Config reference](docs/CONFIG_REFERENCE.md): every included configuration and its actual current keys/values.
- [Previous README](docs/README_BEFORE_WORKFLOW.md): preserved original setup and historical notes.

Commands were checked against source and parsers. Full training, full dataset builds,
model restoration and robot services were not executed to write this documentation.
