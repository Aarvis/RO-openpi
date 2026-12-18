# Configuration reference

Current local values, read without modifying the files. Copy a config for each experiment. Replace machine-specific dataset, checkpoint, model-cache and output paths. Remove smoke-test limits only after validating a small sample. The current defaults are not necessarily those of the blog or scored policy.

Inputs are selected through paths, selection, data/dataset and modality fields. Outputs are selected through output_dir/output_root, manifest_root, shard_root and filename fields. Preserve split and normalization provenance. Horizon, stride, image size, label vocabulary and feature dimensions must match across producers and consumers.

## Origami recipes

The source of truth is [training/config.py](../src/openpi/training/config.py), including inherited dataclass values. Review model, data, weight_loader, freeze_filter, LR multipliers, train/validation budget and checkpoint settings together.

| Recipe | Role |
| --- | --- |
| pi05_origami_checkpoint_spline_vla | Early sampled-data numeric-tactile spline policy. |
| pi05_origami_comp_action_chunk | Competition direct action chunks and FTP image tokens. |
| pi05_origami_comp_action_spline | Cubic coefficient and knot-span-logit targets. |
| pi05_origami_comp_action_bspline_points | Alternative spline point targets. |
| pi05_origami_comp_action_chunk_phase2 | Phase 2 history/planner and action-target settings. |
| pi05_origami_comp_action_chunk_phase3_build | Raw-data mixed-speed shard construction. |
| pi05_origami_comp_action_chunk_phase3 | Shard-only mixed-speed policy training. |

Training uses a Tyro recipe argument; builders usually use --config-name. Run the selected entry point with --help in the installed environment. Phase 3 has a placeholder Phase 2 initialization path that must be resolved before training.

## pyproject.toml

[Configuration](../pyproject.toml)

| Key | Current value |
| --- | --- |
| project.requires-python | ">=3.11" |
| project.dependencies | ["augmax>=0.3.4", "dm-tree>=0.1.8", "einops>=0.8.0", "equinox>=0.11.8", "flatbuffers>=24.3.25", "flax==0.10.2", "fsspec[gcs]>=2024.6.0", "gym-aloha>=0.1.1", "imageio>=2.36.1", "jax[cuda12]==0.5.3", "jaxtyping==0.2.36", "lerobot", "ml_collections==1.0.0", "numpy>=1.22.4,<2.0.0", "numpydantic>=1.6.6", "opencv-python>=4.10.0.84", "openpi-client", "orbax-checkpoint==0.11.13", "pillow>=11.0.0", "sentencepiece>=0.2.0", "torch==2.7.1", "tqdm-loggable>=0.2", "typing-extensions>=4.12.2", "tyro>=0.9.5", "wandb>=0.19.1", "filelock>=3.16.1", "beartype==0.19.0", "treescope>=0.1.7", "transformers==4.53.2", "rich>=14.0.0", "polars>=1.30.0"] |
| tool.uv.override-dependencies | ["ml-dtypes==0.4.1", "tensorstore==0.1.74"] |
| tool.uv.sources.openpi-client.workspace | true |
| tool.uv.sources.lerobot.git | "https://github.com/huggingface/lerobot" |
| tool.uv.sources.lerobot.rev | "0cf864870cf29f4738d3ade893e6fd13fbd7cdb5" |
| tool.uv.sources.dlimp.git | "https://github.com/kvablack/dlimp" |
| tool.uv.sources.dlimp.rev | "ad72ce3a9b414db2185bc0b38461d4101a65477a" |
