# Script and module reference

Read statically from the current local source. This catalog does not execute commands or load weights. Source defaults are not recovered historical run configurations. Internal modules are not commands to run one after another.

## scripts/analyze_origami_vla_token_lengths.py

[Source](../scripts/analyze_origami_vla_token_lengths.py)

Measure actual pi0.5 Origami prompt token lengths before truncation. This scans the manifest rows, serializes the 65D state exactly like the tokenizer, and reports the token-length distribution against model.max_token_len.

**Execution:** entry point, launched from the repository root unless the workflow says otherwise.

**Top-level APIs:** parse_args, _get_tokenizer, build_full_prompt, summarize, _episode_worker, main.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| np.load(episode_root / 'arrays' / 'state_65d.npy', mmap_mode='r') |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

No direct artifact write site was identified statically. Follow the workflow entry point for checkpoint/export destinations; delegated helpers may perform the writes.

| Argument | Behavior / source default |
| --- | --- |
| --config-name | type=str; default='pi05_origami_checkpoint_spline_vla' |
| --manifest-root | type=Path; default=None; help='Optional manifest root override.' |
| --dataset-root | type=Path; default=None; help='Optional dataset root override.' |
| --split | type=str; default='train'; choices=('train', 'val', 'all') |
| --max-rows | type=int; default=None; help='Optional cap on manifest rows.' |
| --num-workers | type=int; default=None; help='Number of episode-parallel workers. Defaults to min(8, cpu_count).' |
| --top-k | type=int; default=10; help='Number of longest samples to print.' |
| --report-distribution | action='store_true'; help='Also collect full token-length distribution (slower, more bookkeeping).' |

## scripts/benchmark_origami_comp_action_chunk_shards.py

[Source](../scripts/benchmark_origami_comp_action_chunk_shards.py)

Benchmark Origami comp action-chunk shard read throughput.

**Execution:** entry point, launched from the repository root unless the workflow says otherwise.

**Top-level APIs:** _stack_tree, _collate_fn, parse_args, main.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

No direct file/model read site was identified statically. This module receives its tensors/configuration from its caller; see the top-level API and workflow.

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

No direct artifact write site was identified statically. Follow the workflow entry point for checkpoint/export destinations; delegated helpers may perform the writes.

| Argument | Behavior / source default |
| --- | --- |
| --config-name | type=str; default='pi05_origami_comp_action_chunk' |
| --shard-root | type=Path; default=None |
| --dataset-root | type=Path; default=None |
| --manifest-root | type=Path; default=None |
| --split | choices=('train', 'val'); default='train' |
| --batch-size | type=int; default=32 |
| --num-workers | type=int; default=0 |
| --num-batches | type=int; default=200 |
| --with-transforms | action='store_true' |
| --shuffle | action=argparse.BooleanOptionalAction; default=False; help='Randomize dataset indices before batching. Disabled by default for mmap shard throughput checks.' |
| --debug-first-samples | type=int; default=0; help='Read this many sequential samples directly before constructing the DataLoader.' |

## scripts/build_origami_comp_action_chunk_manifest.py

[Source](../scripts/build_origami_comp_action_chunk_manifest.py)

Build OpenPI train/val manifests for Origami pi0.5 direct action-chunk training. Rows point at current frame positions; the dataset loader builds action_65d chunks on demand.

**Execution:** entry point, launched from the repository root unless the workflow says otherwise.

**Top-level APIs:** parse_args, _cli_flag_supplied, _path_or_none, _csv, _probability_map_cli_values, _resolve_args_from_config, SemanticCheckpointSpan, EpisodeLabelInfo, SpeedWeightSettings, SpeedWeightContext, PlannerAssignment, PlannerPerturbationSettings, PlannerEpisodeCoverage, _load_episode_table, _load_split_from_checkpoint_planner, _make_split, _parse_probability_map, _parse_int_probability_map, _exact_category_counts, _assign_categories, _build_planner_assignments, _episode_speed_scores, _planner_assignment_summary, _planner_required_feature_keys, _npz_first_axis_length, _planner_episode_coverage, _load_speed_weight_settings, _load_planner_perturbation_settings, _load_label_payload, _select_valid_label_payload, _load_label_info, _build_duration_medians, _semantic_weight, _build_speed_weight_context, _frame_speed_weights, _action_chunk_sample_weights, _weight_stats, _read_frame_index, _read_timestamps, _default_train_planner_view_modes, _default_val_planner_view_modes, _resolve_planner_view_modes, _attach_planner_rows, _attach_disabled_planner_rows, _seed_for, _span_for_frame, _donor_window, _planner_index_position_map, _attach_planner_perturbations, _planner_perturbation_summary, _build_split_frame, main.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| pd.read_parquet(path) |
| pd.read_parquet(index_path) |
| path.read_text(encoding='utf-8') |
| pd.read_parquet(planner_index_path) |
| np.load(path, mmap_mode='r') |
| pd.read_parquet(index_path, columns=['frame_position']) |
| np.load(arrays_path, allow_pickle=False) |
| np.load(state_path, mmap_mode='r') |
| np.load(action_path, mmap_mode='r') |
| np.load(tactile_path, mmap_mode='r') |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

| Source write expression |
| --- |
| train_frame.to_parquet(train_path, index=False) |
| val_frame.to_parquet(val_path, index=False) |
| (output_root / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8') |

| Argument | Behavior / source default |
| --- | --- |
| --config-name | type=str; default=None; help='Optional OpenPI training config name to use as the manifest-builder source of truth.' |
| --dataset-root | type=Path; default=None |
| --output-root | type=Path; default=None |
| --checkpoint-planner-manifest-root | type=Path; default=None; help='Optional root containing manifest.json with checkpoint-planner train/val episode split.' |
| --ignore-checkpoint-planner-split | action=argparse.BooleanOptionalAction; default=False; help='Do not reuse the train/val split from --checkpoint-planner-manifest-root. Use this when checkpoint-planner exports are used as features but VLA training should build its own split.' |
| --num-val-episodes | type=int; default=12 |
| --val-seed | type=int; default=1234 |
| --val-episode-uids | type=str; default=''; help='Comma-separated explicit validation episode UIDs. Overrides --num-val-episodes.' |
| --frame-stride | type=int; default=1 |
| --action-horizon | type=int; default=10 |
| --action-chunk-stride | type=int; default=1 |
| --common-horizon-max-stride | type=int; default=1; help='Require every retained start to support this maximum action stride. For Phase 3 H25/S1..S5 use 5; this removes all incomplete horizons and therefore eliminates action-mask storage.' |
| --force-planner-disabled | action=argparse.BooleanOptionalAction; default=False; help='Attach planner_enabled=false rows even when no planner export root is configured.' |
| --keep-horizon-clipped | action=argparse.BooleanOptionalAction; default=False; help='Keep tail frames that do not have a complete future action chunk. By default they are dropped.' |
| --planner-export-root | type=Path; default=None; help='Optional checkpoint-planner VLA rollout export root.' |
| --planner-assignment-mode | choices=('expand_view_modes', 'episode_sampled'); default='expand_view_modes'; help='How planner exports are attached. expand_view_modes keeps the historical behavior of one row per requested view mode. episode_sampled assigns one planner policy, or planner dropout, per episode.' |
| --train-planner-view-modes | nargs='*'; default=None; help='Planner history/view modes to include for train. Defaults to all four exported modes.' |
| --val-planner-view-modes | nargs='*'; default=None; help='Planner history/view modes to include for val. Defaults to frame_stride_10 and random_mix.' |
| --planner-branch | type=str; default='posterior' |
| --planner-value-variant | choices=('final', 'raw'); default='final'; help='Planner belief/checkpoint variant to consume. final uses prior-gamma adjusted exports; raw uses raw logits/belief.' |
| --planner-assignment-seed | type=int; default=1234 |
| --planner-dropout-episode-prob | type=float; default=0.16; help='Target episode-level planner-drop probability in episode_sampled mode. When coverage gating is enabled, forced-disabled incomplete episodes count toward this total.' |
| --planner-force-dropout-on-incomplete-episode | action=argparse.BooleanOptionalAction; default=False; help='Before episode-level assignment, force planner dropout for an episode unless every valid action-chunk start is present in every --planner-required-complete-view-modes export.' |
| --planner-required-complete-view-modes | nargs='*'; default=None; help='Planner exports that must each fully cover an episode before it may receive planner prefixes. For Phase 2 use: frame_stride_25 frame_stride_30 random_mix.' |
| --planner-speed-stratified-assignment | action=argparse.BooleanOptionalAction; default=False; help='Balance planner-dropped and planner-present episodes within episode-speed quantile bins.' |
| --planner-speed-stratification-bins | type=int; default=10; help='Number of non-empty episode-speed bins used for planner assignment.' |
| --planner-perturb-present-row-prob | type=float; default=0.0; help='Conditional probability of perturbing a row from a planner-enabled episode. A perturbed row keeps its history latent but gets decision features from a stable neighboring checkpoint.' |
| --planner-perturb-offset-probs | nargs='*'; default=None; help='Neighbor-offset probability map, e.g. -2=0.1 -1=0.4 1=0.4 2=0.1.' |
| --planner-perturb-previous-tail-fraction | type=float; default=0.3 |
| --planner-perturb-next-head-fraction | type=float; default=0.3 |
| --planner-perturb-previous-two-tail-fraction | type=float; default=0.1 |
| --planner-perturb-next-two-head-fraction | type=float; default=0.1 |
| --planner-perturb-seed | type=int; default=5678 |
| --planner-view-mode-probs | nargs='*'; default=None; help='View-mode probability map for episode_sampled mode, e.g. frame_stride_10=0.5 random_mix=0.25 fixed_7=0.25 fixed_15=0.0. Defaults to that distribution.' |
| --planner-branch-probs | nargs='*'; default=None; help='Planner branch probability map for episode_sampled mode, e.g. posterior=0.5 prior=0.5. Defaults to posterior=0.5 prior=0.5.' |
| --planner-index-name | type=str; default='planner_vla_rollout_index.parquet' |
| --planner-arrays-name | type=str; default='planner_vla_rollout_features.npz' |
| --planner-complete-marker-name | type=str; default='export_complete.marker' |
| --require-planner-complete-marker | action=argparse.BooleanOptionalAction; default=True; help='Require export_complete.marker for each requested planner export.' |
| --allow-missing-planner-rows | action='store_true'; help='Drop action-chunk rows without matching planner export rows instead of raising.' |
| --speed-weighting | action=argparse.BooleanOptionalAction; default=False; help='Compute checkpoint-speed sample weights. Each action-chunk row receives the mean frame weight over its future action horizon.' |
| --speed-label-relpaths | nargs='*'; default=['labels/checkpoints.json', 'labels/transfer_checkpoints.json']; help='Episode-relative label files to try, in priority order, when --speed-weighting is enabled.' |
| --speed-stats-split | choices=('train', 'val', 'all'); default='train'; help='Episode split used to compute per-checkpoint median durations.' |
| --speed-semantic-group-size | type=int; default=2 |
| --speed-final-unpaired-policy | choices=('keep', 'drop', 'error'); default='keep'; help='How to handle a trailing label group smaller than --speed-semantic-group-size.' |
| --speed-done-policy | choices=('neutral', 'weighted'); default='neutral'; help='Use neutral weight 1.0 for done/reset spans, or include them in speed weighting.' |
| --speed-alpha | type=float; default=1.5 |
| --speed-min-weight | type=float; default=0.5 |
| --speed-max-weight | type=float; default=2.0 |
| --speed-epsilon-frames | type=float; default=1e-06 |
| --speed-weight-val | action=argparse.BooleanOptionalAction; default=False; help='Also write speed-efficiency weights into validation rows. By default validation stays unweighted.' |
| --train-index-name | type=str; default='train_index.parquet' |
| --val-index-name | type=str; default='val_index.parquet' |

## scripts/build_origami_comp_action_chunk_phase3_shards.py

[Source](../scripts/build_origami_comp_action_chunk_phase3_shards.py)

Build resumable Origami Phase-3 mixed-speed shards.

**Execution:** entry point, launched from the repository root unless the workflow says otherwise.

**Top-level APIs:** parse_args, _resolve, _season, _episode_infos, _plan_shards, _source_rows_files, _remove_temporary_source_rows, _build_fingerprint, _phase3_row_bytes, _marker, _emit_progress, _write_episode, _build_one, main.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| np.load(arrays_root / 'state_65d.npy', mmap_mode='r') |
| np.load(arrays_root / settings.action_filename, mmap_mode='r') |
| np.load(arrays_root / settings.tactile_filename, mmap_mode='r') |
| pd.read_parquet(metadata_path) |
| (shard_root / _phase3.SHARD_MANIFEST_FILENAME).read_text(encoding='utf-8') |
| pd.read_parquet(task['source_rows_path']) |
| pd.read_parquet(incomplete / _phase3.ROWS_FILENAME) |
| state_path.read_text(encoding='utf-8') |
| done.read_text(encoding='utf-8') |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

| Source write expression |
| --- |
| source.to_parquet(path, index=False) |
| (incomplete / _phase3.COMPLETE_MARKER).write_text('complete\n', encoding='utf-8') |
| rows.to_parquet(incomplete / _phase3.ROWS_FILENAME, index=False) |

| Argument | Behavior / source default |
| --- | --- |
| --config-name | default='pi05_origami_comp_action_chunk_phase3_build' |
| --dataset-root | type=Path; default=None |
| --manifest-root | type=Path; default=None |
| --shard-root | type=Path; default=None |
| --split | choices=('train', 'val', 'all'); default=None |
| --num-workers | type=int; default=None |
| --target-shard-bytes | type=str; default=None |
| --max-episodes-per-shard | type=int; default=None |
| --seed | type=int; default=None |
| --progress-update-frames | type=int; default=None; help='Send a live worker-progress update after this many decoded frames (default: config value, 256).' |
| --plan-only | action='store_true' |
| --start-shard | type=int; default=0 |
| --max-shards | type=int; default=None |
| --overwrite | action=argparse.BooleanOptionalAction; default=None |

## scripts/build_origami_comp_action_chunk_shards.py

[Source](../scripts/build_origami_comp_action_chunk_shards.py)

Build uncompressed, memory-mappable Origami pi0.5 comp action-chunk shards. Each shard owns complete episodes only; episodes are never split across shards.

**Execution:** entry point, launched from the repository root unless the workflow says otherwise.

**Top-level APIs:** parse_args, _resolve, _load_episode_table, _check_manifest_metadata, _infer_season, _make_episode_infos, _target_bytes, _build_plan, _write_plan_files, _assert_child_path, _load_npz, _array_specs, _planner_zero_values, _progress_put, _init_worker, _build_one_shard, _update_manifest_completion, _short_episode_uid, _run_shard_tasks_with_progress, main.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| np.load(path, allow_pickle=False) |
| pd.read_parquet(metadata_path) |
| manifest_path.read_text(encoding='utf-8') |
| pd.read_parquet(plan_path) |
| pd.read_parquet(source_rows_path) |
| np.load(arrays_root / 'state_65d.npy', mmap_mode='r') |
| np.load(arrays_root / settings.action_filename, mmap_mode='r') |
| np.load(arrays_root / settings.tactile_filename, mmap_mode='r') |
| metadata_path.read_text(encoding='utf-8') |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

| Source write expression |
| --- |
| plan_frame.to_parquet(plan_path, index=False) |
| manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8') |
| shard_rows.to_parquet(source_rows_path, index=False) |
| rows.to_parquet(tmp_dir / build.rows_name, index=False) |
| (tmp_dir / build.metadata_name).write_text(json.dumps(metadata, indent=2), encoding='utf-8') |
| (tmp_dir / build.complete_marker_name).write_text('complete\n', encoding='utf-8') |
| failure_path.write_text(json.dumps(all_failures, indent=2), encoding='utf-8') |

| Argument | Behavior / source default |
| --- | --- |
| --config-name | type=str; default='pi05_origami_comp_action_chunk' |
| --dataset-root | type=Path; default=None |
| --manifest-root | type=Path; default=None |
| --shard-root | type=Path; default=None |
| --split | choices=('train', 'val', 'all'); default=None |
| --target-shard-bytes | type=str; default=None |
| --target-num-shards | type=int; default=None |
| --max-episodes-per-shard | type=int; default=None |
| --num-workers | type=int; default=None |
| --seed | type=int; default=None |
| --row-order | choices=('episode_sequential', 'shuffled_index'); default=None |
| --image-size | type=int; default=None |
| --start-shard | type=int; default=0 |
| --max-shards | type=int; default=None |
| --plan-only | action='store_true' |
| --overwrite | action=argparse.BooleanOptionalAction; default=None |
| --skip-existing | action=argparse.BooleanOptionalAction; default=None |
| --progress-update-frames | type=int; default=None |
| --progress-max-active-bars | type=int; default=None |
| --progress-poll-seconds | type=float; default=None |
| --progress-leave-active-bars | action=argparse.BooleanOptionalAction; default=None |

## scripts/build_origami_comp_action_spline_manifest.py

[Source](../scripts/build_origami_comp_action_spline_manifest.py)

Build OpenPI train/val manifests for Origami pi0.5 comp action-spline training. Rows point at local delta cubic spline targets generated per source frame.

**Execution:** entry point, launched from the repository root unless the workflow says otherwise.

**Top-level APIs:** parse_args, _cli_flag_supplied, _resolve_args_from_config, _normalize_target_index, _spline_sample_weights, _build_split_frame, main.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| pd.read_parquet(target_index_path) |
| np.load(target_npz_path, allow_pickle=False) |
| np.load(state_path, mmap_mode='r') |
| np.load(tactile_path, mmap_mode='r') |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

| Source write expression |
| --- |
| train_frame.to_parquet(train_path, index=False) |
| val_frame.to_parquet(val_path, index=False) |
| (output_root / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8') |

| Argument | Behavior / source default |
| --- | --- |
| --config-name | type=str; default=None |
| --dataset-root | type=Path; default=None |
| --output-root | type=Path; default=None |
| --checkpoint-planner-manifest-root | type=Path; default=None |
| --ignore-checkpoint-planner-split | action=argparse.BooleanOptionalAction; default=False |
| --num-val-episodes | type=int; default=12 |
| --val-seed | type=int; default=1234 |
| --val-episode-uids | type=str; default='' |
| --frame-stride | type=int; default=1 |
| --local-target-npz-name | type=str; default='local_delta_action_cubic_knotspans10.npz' |
| --local-target-index-name | type=str; default='local_delta_action_cubic_knotspans10_index.parquet' |
| --target-knot-spans | type=int; default=10 |
| --max-control-points | type=int; default=13 |
| --max-span-count | type=int; default=10 |
| --degree | type=int; default=3 |
| --planner-export-root | type=Path; default=None |
| --planner-assignment-mode | choices=('expand_view_modes', 'episode_sampled'); default='expand_view_modes' |
| --train-planner-view-modes | nargs='*'; default=None |
| --val-planner-view-modes | nargs='*'; default=None |
| --planner-branch | type=str; default='posterior' |
| --planner-value-variant | choices=('final', 'raw'); default='final' |
| --planner-assignment-seed | type=int; default=1234 |
| --planner-dropout-episode-prob | type=float; default=0.16 |
| --planner-view-mode-probs | nargs='*'; default=None |
| --planner-branch-probs | nargs='*'; default=None |
| --planner-index-name | type=str; default='planner_vla_rollout_index.parquet' |
| --planner-arrays-name | type=str; default='planner_vla_rollout_features.npz' |
| --planner-complete-marker-name | type=str; default='export_complete.marker' |
| --require-planner-complete-marker | action=argparse.BooleanOptionalAction; default=True |
| --allow-missing-planner-rows | action='store_true' |
| --speed-weighting | action=argparse.BooleanOptionalAction; default=False |
| --speed-label-relpaths | nargs='*'; default=['labels/checkpoints.json', 'labels/transfer_checkpoints.json'] |
| --speed-stats-split | choices=('train', 'val', 'all'); default='train' |
| --speed-semantic-group-size | type=int; default=2 |
| --speed-final-unpaired-policy | choices=('keep', 'drop', 'error'); default='keep' |
| --speed-done-policy | choices=('neutral', 'weighted'); default='neutral' |
| --speed-alpha | type=float; default=1.5 |
| --speed-min-weight | type=float; default=0.5 |
| --speed-max-weight | type=float; default=2.0 |
| --speed-epsilon-frames | type=float; default=1e-06 |
| --speed-weight-val | action=argparse.BooleanOptionalAction; default=False |
| --train-index-name | type=str; default='train_index.parquet' |
| --val-index-name | type=str; default='val_index.parquet' |

## scripts/build_origami_comp_action_spline_shards.py

[Source](../scripts/build_origami_comp_action_spline_shards.py)

Build uncompressed, memory-mappable Origami pi0.5 comp action-spline shards. Each shard owns complete episodes only; episodes are never split across shards.

**Execution:** entry point, launched from the repository root unless the workflow says otherwise.

**Top-level APIs:** parse_args, _resolve, _load_episode_table, _check_manifest_metadata, _infer_season, _make_episode_infos, _target_bytes, _build_plan, _write_plan_files, _assert_child_path, _load_npz, _array_specs, _planner_zero_values, _progress_put, _init_worker, _build_one_shard, _update_manifest_completion, _short_episode_uid, _run_shard_tasks_with_progress, main.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| np.load(path, allow_pickle=False) |
| pd.read_parquet(metadata_path) |
| manifest_path.read_text(encoding='utf-8') |
| pd.read_parquet(plan_path) |
| pd.read_parquet(source_rows_path) |
| np.load(arrays_root / 'state_65d.npy', mmap_mode='r') |
| np.load(arrays_root / settings.local_target_npz_name, allow_pickle=False) |
| np.load(arrays_root / settings.tactile_filename, mmap_mode='r') |
| metadata_path.read_text(encoding='utf-8') |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

| Source write expression |
| --- |
| plan_frame.to_parquet(plan_path, index=False) |
| manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8') |
| shard_rows.to_parquet(source_rows_path, index=False) |
| rows.to_parquet(tmp_dir / build.rows_name, index=False) |
| (tmp_dir / build.metadata_name).write_text(json.dumps(metadata, indent=2), encoding='utf-8') |
| (tmp_dir / build.complete_marker_name).write_text('complete\n', encoding='utf-8') |
| failure_path.write_text(json.dumps(all_failures, indent=2), encoding='utf-8') |

| Argument | Behavior / source default |
| --- | --- |
| --config-name | type=str; default='pi05_origami_comp_action_spline' |
| --dataset-root | type=Path; default=None |
| --manifest-root | type=Path; default=None |
| --shard-root | type=Path; default=None |
| --split | choices=('train', 'val', 'all'); default=None |
| --target-shard-bytes | type=str; default=None |
| --target-num-shards | type=int; default=None |
| --max-episodes-per-shard | type=int; default=None |
| --num-workers | type=int; default=None |
| --seed | type=int; default=None |
| --row-order | choices=('episode_sequential', 'shuffled_index'); default=None |
| --image-size | type=int; default=None |
| --start-shard | type=int; default=0 |
| --max-shards | type=int; default=None |
| --plan-only | action='store_true' |
| --overwrite | action=argparse.BooleanOptionalAction; default=None |
| --skip-existing | action=argparse.BooleanOptionalAction; default=None |
| --progress-update-frames | type=int; default=None |
| --progress-max-active-bars | type=int; default=None |
| --progress-poll-seconds | type=float; default=None |
| --progress-leave-active-bars | action=argparse.BooleanOptionalAction; default=None |

## scripts/build_origami_vla_manifest.py

[Source](../scripts/build_origami_vla_manifest.py)

Build Origami VLA OpenPI train/val manifests.

**Execution:** entry point, launched from the repository root unless the workflow says otherwise.

**Top-level APIs:** parse_args, load_config, resolve_episode_selection, ensure_modalities, build_split_frame, main.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| load_config(args.config) |
| path.read_text(encoding='utf-8') |
| pd.read_parquet(episode_root / 'arrays' / local_target_parquet_name) |
| (planner_split_manifest_root / 'manifest.json').read_text(encoding='utf-8') |
| pd.read_parquet(speed_weight_path) |
| pd.read_parquet(planner_index_path) |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

| Source write expression |
| --- |
| train_frame.to_parquet(train_path, index=False) |
| val_frame.to_parquet(val_path, index=False) |
| (output_root / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8') |

| Argument | Behavior / source default |
| --- | --- |
| --config | type=Path; required=True; help='JSON config path.' |

## scripts/compute_origami_comp_action_bspline_point_norm_stats.py

[Source](../scripts/compute_origami_comp_action_bspline_point_norm_stats.py)

Compute train-split normalization stats for the Origami pi0.5 B-spline point config. This writes state, tactile_prompt, physical B-spline point, and width-logit q01/q99 stats.

**Execution:** entry point, launched from the repository root unless the workflow says otherwise.

**Top-level APIs:** parse_args, _resolve_settings, main.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| np.load(arrays_root / 'state_65d.npy', mmap_mode='r') |
| np.load(arrays_root / settings.tactile_filename, mmap_mode='r') |
| np.load(arrays_root / settings.local_target_npz_name, allow_pickle=False) |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

| Source write expression |
| --- |
| _normalize.save(output_dir, norm_stats) |

| Argument | Behavior / source default |
| --- | --- |
| --config-name | type=str; default='pi05_origami_comp_action_bspline_points' |
| --manifest-root | type=Path; default=None; help='Optional manifest root override.' |
| --dataset-root | type=Path; default=None; help='Optional dataset root override.' |
| --split | type=str; default='train'; choices=('train', 'all') |
| --max-rows | type=int; default=None; help='Optional cap on manifest rows.' |
| --chunk-size | type=int; default=8192; help='Rows to process per episode chunk.' |
| --output-dir | type=Path; default=None; help='Optional output directory override.' |

## scripts/compute_origami_comp_action_chunk_norm_stats.py

[Source](../scripts/compute_origami_comp_action_chunk_norm_stats.py)

Compute train-split normalization stats for the Origami pi0.5 action-chunk config. This writes state, delta action-chunk, and tactile_prompt q01/q99 stats.

**Execution:** entry point, launched from the repository root unless the workflow says otherwise.

**Top-level APIs:** parse_args, _resolve_settings, main.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| np.load(arrays_root / 'state_65d.npy', mmap_mode='r') |
| np.load(arrays_root / settings.action_filename, mmap_mode='r') |
| np.load(arrays_root / settings.tactile_filename, mmap_mode='r') |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

| Source write expression |
| --- |
| _normalize.save(output_dir, norm_stats) |

| Argument | Behavior / source default |
| --- | --- |
| --config-name | type=str; default='pi05_origami_comp_action_chunk' |
| --manifest-root | type=Path; default=None; help='Optional manifest root override.' |
| --dataset-root | type=Path; default=None; help='Optional dataset root override.' |
| --split | type=str; default='train'; choices=('train', 'all') |
| --max-rows | type=int; default=None; help='Optional cap on manifest rows.' |
| --chunk-size | type=int; default=8192; help='Rows to process per episode chunk.' |

## scripts/compute_origami_comp_action_chunk_phase3_norm_stats.py

[Source](../scripts/compute_origami_comp_action_chunk_phase3_norm_stats.py)

Compute Phase-3 state/tactile/action-delta normalization stats.

**Execution:** entry point, launched from the repository root unless the workflow says otherwise.

**Top-level APIs:** _args, _array, main.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| np.load(directory / 'arrays' / f'{name}.npy', mmap_mode='r') |
| np.load(plan_file, mmap_mode='r') |
| (spec.shard_dir / _phase3.METADATA_FILENAME).read_text(encoding='utf-8') |
| manifest_path.read_bytes() |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

| Source write expression |
| --- |
| _normalize.save(output_dir, norm_stats) |
| (output_dir / PROVENANCE_FILENAME).write_text(json.dumps(provenance, indent=2, sort_keys=True), encoding='utf-8') |

| Argument | Behavior / source default |
| --- | --- |
| --config-name | default='pi05_origami_comp_action_chunk_phase3' |
| --shard-root | type=Path; default=None |
| --output-dir | type=Path; default=None |
| --physical-chunk-rows | type=int; default=8192 |
| --logical-chunk-rows | type=int; default=8192 |
| --overwrite | action='store_true' |

## scripts/compute_origami_comp_action_spline_norm_stats.py

[Source](../scripts/compute_origami_comp_action_spline_norm_stats.py)

Compute train-split normalization stats for the Origami pi0.5 comp action-spline config. The shard target stores physical span widths; this script converts them to centered log-width logits before accumulating span stats.

**Execution:** entry point, launched from the repository root unless the workflow says otherwise.

**Top-level APIs:** parse_args, _resolve_settings, _span_widths_to_centered_logits, main.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| np.load(arrays_dir / 'state.npy', mmap_mode='r') |
| np.load(arrays_dir / 'tactile.npy', mmap_mode='r') |
| np.load(arrays_dir / 'actions.npy', mmap_mode='r') |
| np.load(arrays_dir / 'action_mask.npy', mmap_mode='r') |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

| Source write expression |
| --- |
| _normalize.save(output_dir, norm_stats) |

| Argument | Behavior / source default |
| --- | --- |
| --config-name | type=str; default='pi05_origami_comp_action_spline' |
| --shard-root | type=Path; default=None; help='Optional shard root override.' |
| --dataset-root | type=Path; default=None; help='Optional dataset root override.' |
| --split | type=str; default='train'; choices=('train', 'all') |
| --max-rows | type=int; default=None; help='Optional cap on rows used for stats.' |
| --chunk-size | type=int; default=8192; help='Rows to process per shard chunk.' |
| --output-dir | type=Path; default=None; help='Optional output directory override.' |

## scripts/compute_origami_vla_norm_stats.py

[Source](../scripts/compute_origami_vla_norm_stats.py)

Compute Origami VLA state/action normalization stats and tactile conditioning stats.

**Execution:** entry point, launched from the repository root unless the workflow says otherwise.

**Top-level APIs:** parse_args, main.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| np.load(episode_root / 'arrays' / 'state_65d.npy', mmap_mode='r') |
| np.load(episode_root / 'arrays' / settings.local_target_npz_name, allow_pickle=False) |
| np.load(episode_root / 'arrays' / settings.tactile_filename, mmap_mode='r') |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

| Source write expression |
| --- |
| _normalize.save(output_dir, norm_stats) |

| Argument | Behavior / source default |
| --- | --- |
| --config-name | type=str; default='pi05_origami_checkpoint_spline_vla' |
| --manifest-root | type=Path; default=None; help='Optional manifest root override.' |
| --dataset-root | type=Path; default=None; help='Optional dataset root override.' |
| --max-rows | type=int; default=None; help='Optional cap on train rows.' |
| --chunk-size | type=int; default=2048; help='Number of manifest rows to aggregate before updating running statistics.' |

## scripts/replan_origami_comp_action_chunk_phase3_shards.py

[Source](../scripts/replan_origami_comp_action_chunk_phase3_shards.py)

Atomically replan completed Origami Phase-3 virtual sample plans.

**Execution:** entry point, launched from the repository root unless the workflow says otherwise.

**Top-level APIs:** _args, _resolve, _atomic_save_plan, _validate_required_action_arrays, _is_current_plan, _replan_one, main.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| np.load(plan_path, mmap_mode='r') |
| np.load(path, mmap_mode='r') |
| pd.read_parquet(rows_path) |
| manifest_path.read_text(encoding='utf-8') |
| metadata_path.read_text(encoding='utf-8') |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

| Source write expression |
| --- |
| np.save(handle, plan, allow_pickle=False) |

| Argument | Behavior / source default |
| --- | --- |
| --config-name | default='pi05_origami_comp_action_chunk_phase3_build' |
| --shard-root | type=Path; default=None |
| --split | choices=('train', 'val', 'all'); default=None |
| --num-workers | type=int; default=None |
| --plan-only | action='store_true'; help='Report target shards and coverage without writing anything.' |

## scripts/report_origami_comp_action_chunk_phase3_training_plan.py

[Source](../scripts/report_origami_comp_action_chunk_phase3_training_plan.py)

Report a completed Phase-3 logical training pass.

**Execution:** entry point, launched from the repository root unless the workflow says otherwise.

**Top-level APIs:** main.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| np.load(spec.shard_dir / str(metadata['virtual_plan']['filename']), mmap_mode='r') |
| (spec.shard_dir / _phase3.METADATA_FILENAME).read_text(encoding='utf-8') |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

No direct artifact write site was identified statically. Follow the workflow entry point for checkpoint/export destinations; delegated helpers may perform the writes.

| Argument | Behavior / source default |
| --- | --- |
| --config-name | default='pi05_origami_comp_action_chunk_phase3' |
| --shard-root | type=Path; default=None |
| --global-batch-size | type=int; default=None |

## scripts/scan_origami_comp_prompt_token_lengths.py

[Source](../scripts/scan_origami_comp_prompt_token_lengths.py)

Measure pi0.5 Origami action-chunk prompt token lengths for the fixed task text, 65D state, and 60D tactile prompt fields.

**Execution:** entry point, launched from the repository root unless the workflow says otherwise.

**Top-level APIs:** parse_args, _get_tokenizer, _normalize_quantile, _build_full_prompt, _summarize, _episode_worker, main.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| np.load(arrays_root / 'state_65d.npy', mmap_mode='r') |
| np.load(arrays_root / 'tactile_60d.npy', mmap_mode='r') |
| _normalize.load(stats_dir) |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

No direct artifact write site was identified statically. Follow the workflow entry point for checkpoint/export destinations; delegated helpers may perform the writes.

| Argument | Behavior / source default |
| --- | --- |
| --config-name | type=str; default='pi05_origami_comp_action_chunk' |
| --manifest-root | type=Path; default=None; help='Optional manifest root override.' |
| --dataset-root | type=Path; default=None; help='Optional dataset root override.' |
| --assets-dir | type=Path; default=None; help='Optional norm-stats directory override.' |
| --split | type=str; default='train'; choices=('train', 'val', 'all') |
| --max-rows | type=int; default=None; help='Optional cap on manifest rows.' |
| --num-workers | type=int; default=None; help='Episode-parallel workers; defaults to min(8, CPU count).' |
| --top-k | type=int; default=10; help='Number of longest samples to print.' |

## scripts/train.py

[Source](../scripts/train.py)

Support implementation. The top-level APIs below identify its responsibilities; see the workflow README for when it is used.

**Execution:** entry point, launched from the repository root unless the workflow says otherwise.

**Top-level APIs:** _should_save_checkpoint, init_logging, init_wandb, _load_weights_and_validate, init_train_state, train_step, eval_step, main.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| loader.load(params_shape) |
| (ckpt_dir / 'wandb_id.txt').read_text() |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

| Source write expression |
| --- |
| (ckpt_dir / 'wandb_id.txt').write_text(wandb.run.id) |

## scripts/verify_origami_comp_action_bspline_point_norm_roundtrip.py

[Source](../scripts/verify_origami_comp_action_bspline_point_norm_roundtrip.py)

Verify B-spline point targets after normalization: generated points/logits -> normalize -> unnormalize -> solve control points -> compare dense curve against the source local delta spline.

**Execution:** entry point, launched from the repository root unless the workflow says otherwise.

**Top-level APIs:** parse_args, _resolve, _load_norm_stats, _apply_norm, _apply_unnorm, _softmax_widths, _clamped_knots_from_widths, _basis_matrix, _source_sample, _summarize, main.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| _normalize.load(_download.maybe_download(str(path))) |
| np.load(arrays_root / settings.local_target_npz_name, allow_pickle=False) |
| np.load(arrays_root / args.source_local_target_npz_name, allow_pickle=False) |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

No direct artifact write site was identified statically. Follow the workflow entry point for checkpoint/export destinations; delegated helpers may perform the writes.

| Argument | Behavior / source default |
| --- | --- |
| --config-name | type=str; default='pi05_origami_comp_action_bspline_points' |
| --dataset-root | type=Path; default=None |
| --manifest-root | type=Path; default=None |
| --norm-stats-dir | type=Path; default=None |
| --source-local-target-npz-name | type=str; default='local_delta_action_cubic_knotspans10.npz' |
| --split | choices=('train', 'val', 'all'); default='train' |
| --max-rows | type=int; default=None |
| --dense-sample-intervals | type=int; default=120 |
| --roundtrip-tolerance | type=float; default=1e-05 |
| --progress-update-rows | type=int; default=1024 |

## scripts/verify_origami_comp_action_chunk_manifest.py

[Source](../scripts/verify_origami_comp_action_chunk_manifest.py)

Verify an Origami pi0.5 comp action-chunk manifest before VLA training. This is CPU-only and checks dataset files, horizon rows, planner assignment coverage, and planner rollout export pointers.

**Execution:** entry point, launched from the repository root unless the workflow says otherwise.

**Top-level APIs:** parse_args, _cli_flag_supplied, _probability_map_cli_values, _resolve_args_from_config, _load_manifest, _load_split_frame, _parse_probability_map, _row_bool, _planner_key, _planner_state_key, _check, _split_episode_uids, _planner_episode_table, _check_ratio, _check_dataset_files, _check_planner_exports, _summarize_assignments, main.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| pd.read_parquet(path) |
| path.read_text(encoding='utf-8') |
| pd.read_parquet(index_path) |
| np.load(arrays_path, allow_pickle=False) |
| np.load(path, mmap_mode='r') |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

No direct artifact write site was identified statically. Follow the workflow entry point for checkpoint/export destinations; delegated helpers may perform the writes.

| Argument | Behavior / source default |
| --- | --- |
| --config-name | type=str; default=None; help='Optional OpenPI training config name to use as the manifest-verifier source of truth.' |
| --manifest-root | type=Path; default=None |
| --dataset-root | type=Path; default=None |
| --train-index-name | type=str; default='train_index.parquet' |
| --val-index-name | type=str; default='val_index.parquet' |
| --planner-arrays-name | type=str; default='planner_vla_rollout_features.npz' |
| --planner-index-name | type=str; default='planner_vla_rollout_index.parquet' |
| --planner-complete-marker-name | type=str; default='export_complete.marker' |
| --require-planner-complete-marker | action=argparse.BooleanOptionalAction; default=True |
| --check-dataset-files | action=argparse.BooleanOptionalAction; default=True |
| --expect-train-episodes | type=int; default=None |
| --expect-val-episodes | type=int; default=None |
| --expect-planner-enabled-ratio | type=float; default=None |
| --planner-enabled-ratio-tolerance | type=float; default=0.02 |
| --expect-view-mode-probs | nargs='*'; default=None |
| --expect-branch-probs | nargs='*'; default=None |
| --ratio-tolerance | type=float; default=0.03 |
| --expect-planner-value-variant | choices=('final', 'raw'); default=None |
| --planner-belief-dim | type=int; default=29 |
| --planner-progress-dim | type=int; default=2 |
| --planner-uncertainty-dim | type=int; default=3 |
| --planner-history-dim | type=int; default=512 |

## scripts/verify_origami_comp_action_chunk_phase3_loader.py

[Source](../scripts/verify_origami_comp_action_chunk_phase3_loader.py)

Verify portable Phase-3 logical loader behavior.

**Execution:** entry point, launched from the repository root unless the workflow says otherwise.

**Top-level APIs:** _args, main.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| pd.read_parquet(spec.shard_dir / _phase3.ROWS_FILENAME) |
| np.load(spec.shard_dir / str(metadata['virtual_plan']['filename']), mmap_mode='r') |
| np.load(arrays_dir / 'tactile_raw_available.npy', mmap_mode='r') |
| np.load(arrays_dir / 'planner_available.npy', mmap_mode='r') |
| (spec.shard_dir / _phase3.METADATA_FILENAME).read_text(encoding='utf-8') |
| np.load(arrays_dir / f'{array_name}.npy', mmap_mode='r') |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

No direct artifact write site was identified statically. Follow the workflow entry point for checkpoint/export destinations; delegated helpers may perform the writes.

| Argument | Behavior / source default |
| --- | --- |
| --config-name | default='pi05_origami_comp_action_chunk_phase3' |
| --shard-root | type=Path; default=None |
| --split | choices=('train', 'val'); default='train' |
| --global-batch-size | type=int; default=None |
| --logical-chunk-rows | type=int; default=8192 |
| --loader-samples | type=int; default=256 |
| --seed | type=int; default=1234 |

## scripts/verify_origami_comp_action_chunk_phase3_manifest.py

[Source](../scripts/verify_origami_comp_action_chunk_phase3_manifest.py)

Verify Phase-3 source manifests.

**Execution:** entry point, launched from the repository root unless the workflow says otherwise.

**Top-level APIs:** main.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| pd.read_parquet(root / data.manifest_build.train_index_name) |
| pd.read_parquet(root / data.manifest_build.val_index_name) |
| (root / 'manifest.json').read_text(encoding='utf-8') |
| np.load(dataset_root / 'episodes' / str(uid) / 'arrays' / data.action_filename, mmap_mode='r') |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

No direct artifact write site was identified statically. Follow the workflow entry point for checkpoint/export destinations; delegated helpers may perform the writes.

| Argument | Behavior / source default |
| --- | --- |
| --config-name | default='pi05_origami_comp_action_chunk_phase3_build' |
| --manifest-root | type=Path; default=None |
| --dataset-root | type=Path; default=None |

## scripts/verify_origami_comp_action_chunk_phase3_norm_stats.py

[Source](../scripts/verify_origami_comp_action_chunk_phase3_norm_stats.py)

Verify Phase-3 normalization assets.

**Execution:** entry point, launched from the repository root unless the workflow says otherwise.

**Top-level APIs:** main.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| _normalize.load(norm_dir) |
| (norm_dir / PROVENANCE_FILENAME).read_text(encoding='utf-8') |
| np.load(spec.shard_dir / str(metadata['virtual_plan']['filename']), mmap_mode='r') |
| (spec.shard_dir / _phase3.METADATA_FILENAME).read_text(encoding='utf-8') |
| (root / _phase3.SHARD_MANIFEST_FILENAME).read_bytes() |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

No direct artifact write site was identified statically. Follow the workflow entry point for checkpoint/export destinations; delegated helpers may perform the writes.

| Argument | Behavior / source default |
| --- | --- |
| --config-name | default='pi05_origami_comp_action_chunk_phase3' |
| --shard-root | type=Path; default=None |
| --norm-dir | type=Path; default=None |

## scripts/verify_origami_comp_action_chunk_phase3_shards.py

[Source](../scripts/verify_origami_comp_action_chunk_phase3_shards.py)

Verify completed Phase-3 mixed-speed shards without raw data.

**Execution:** entry point, launched from the repository root unless the workflow says otherwise.

**Top-level APIs:** _check_numeric, main.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| (root / _phase3.SHARD_MANIFEST_FILENAME).read_text(encoding='utf-8') |
| pd.read_parquet(rows_path) |
| metadata_path.read_text(encoding='utf-8') |
| np.load(path, mmap_mode='r') |
| np.load(plan_path, mmap_mode='r') |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

No direct artifact write site was identified statically. Follow the workflow entry point for checkpoint/export destinations; delegated helpers may perform the writes.

| Argument | Behavior / source default |
| --- | --- |
| --config-name | default='pi05_origami_comp_action_chunk_phase3' |
| --shard-root | type=Path; default=None |
| --split | choices=('train', 'val', 'all'); default='all' |
| --mode | choices=('structure', 'full'); default='full' |
| --chunk-rows | type=int; default=4096 |
| --max-failures | type=int; default=50 |

## scripts/verify_origami_comp_action_chunk_phase3_source_reconstruction.py

[Source](../scripts/verify_origami_comp_action_chunk_phase3_source_reconstruction.py)

Sample Phase-3 shard rows against raw source data.

**Execution:** entry point, launched from the repository root unless the workflow says otherwise.

**Top-level APIs:** _frame, main.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| cv2.VideoCapture(str(path)) |
| pd.read_parquet(spec.shard_dir / _phase3.ROWS_FILENAME) |
| np.load(episode_arrays / 'state_65d.npy', mmap_mode='r') |
| np.load(episode_arrays / settings.tactile_filename, mmap_mode='r') |
| np.load(episode_arrays / settings.action_filename, mmap_mode='r') |
| np.load(arrays_dir / f'{name}.npy', mmap_mode='r') |
| np.load(arrays_dir / f'actions_stride_{stride}.npy', mmap_mode='r') |
| np.load(arrays_dir / f'{_chunk.IMAGE_ARRAY_PREFIX}{image_key}.npy', mmap_mode='r') |
| np.load(arrays_dir / 'tactile_deform_images.npy', mmap_mode='r') |
| np.load(arrays_dir / 'tactile_raw_images.npy', mmap_mode='r') |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

No direct artifact write site was identified statically. Follow the workflow entry point for checkpoint/export destinations; delegated helpers may perform the writes.

| Argument | Behavior / source default |
| --- | --- |
| --config-name | default='pi05_origami_comp_action_chunk_phase3_build' |
| --dataset-root | type=Path; default=None |
| --shard-root | type=Path; default=None |
| --split | choices=('train', 'val'); default='train' |
| --num-samples | type=int; default=128 |
| --seed | type=int; default=1234 |
| --include-images | action='store_true' |
| --atol | type=float; default=1e-06 |
| --rtol | type=float; default=1e-05 |

## scripts/verify_origami_comp_action_chunk_shards.py

[Source](../scripts/verify_origami_comp_action_chunk_shards.py)

Verify Origami comp action-chunk shards against source videos, arrays, and planner exports.

**Execution:** entry point, launched from the repository root unless the workflow says otherwise.

**Top-level APIs:** parse_args, _resolve, _read_rgb_frame, _read_live_sample, _compare_array, main.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| cv2.VideoCapture(str(video_path)) |
| np.load(arrays_root / 'state_65d.npy', mmap_mode='r') |
| np.load(arrays_root / settings.action_filename, mmap_mode='r') |
| np.load(arrays_root / settings.tactile_filename, mmap_mode='r') |
| np.load(planner_output_dir / settings.planner_arrays_filename, allow_pickle=False) |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

No direct artifact write site was identified statically. Follow the workflow entry point for checkpoint/export destinations; delegated helpers may perform the writes.

| Argument | Behavior / source default |
| --- | --- |
| --config-name | type=str; default='pi05_origami_comp_action_chunk' |
| --dataset-root | type=Path; default=None |
| --manifest-root | type=Path; default=None |
| --shard-root | type=Path; default=None |
| --split | choices=('train', 'val'); default='train' |
| --num-samples | type=int; default=128 |
| --seed | type=int; default=1234 |
| --image-size | type=int; default=None |
| --rtol | type=float; default=1e-05 |
| --atol | type=float; default=1e-06 |
| --max-failures | type=int; default=20 |

## scripts/verify_origami_comp_action_spline_manifest.py

[Source](../scripts/verify_origami_comp_action_spline_manifest.py)

Verify an Origami pi0.5 comp action-spline manifest before shard building. This checks dataset files, local spline target coverage, planner pointers, and sample weights.

**Execution:** entry point, launched from the repository root unless the workflow says otherwise.

**Top-level APIs:** parse_args, _resolve_args_from_config, _check_dataset_and_targets, _check_spline_rows, main.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

No direct file/model read site was identified statically. This module receives its tensors/configuration from its caller; see the top-level API and workflow.

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

No direct artifact write site was identified statically. Follow the workflow entry point for checkpoint/export destinations; delegated helpers may perform the writes.

| Argument | Behavior / source default |
| --- | --- |
| --config-name | type=str; default=None |
| --manifest-root | type=Path; default=None |
| --dataset-root | type=Path; default=None |
| --train-index-name | type=str; default='train_index.parquet' |
| --val-index-name | type=str; default='val_index.parquet' |
| --local-target-npz-name | type=str; default='local_delta_action_cubic_knotspans10.npz' |
| --local-target-index-name | type=str; default='local_delta_action_cubic_knotspans10_index.parquet' |
| --target-knot-spans | type=int; default=10 |
| --max-control-points | type=int; default=13 |
| --max-span-count | type=int; default=10 |
| --degree | type=int; default=3 |
| --planner-arrays-name | type=str; default='planner_vla_rollout_features.npz' |
| --planner-index-name | type=str; default='planner_vla_rollout_index.parquet' |
| --planner-complete-marker-name | type=str; default='export_complete.marker' |
| --require-planner-complete-marker | action=argparse.BooleanOptionalAction; default=True |
| --check-dataset-files | action=argparse.BooleanOptionalAction; default=True |
| --expect-train-episodes | type=int; default=None |
| --expect-val-episodes | type=int; default=None |
| --expect-planner-enabled-ratio | type=float; default=None |
| --planner-enabled-ratio-tolerance | type=float; default=0.02 |
| --expect-view-mode-probs | nargs='*'; default=None |
| --expect-branch-probs | nargs='*'; default=None |
| --ratio-tolerance | type=float; default=0.03 |
| --expect-planner-value-variant | choices=('final', 'raw'); default=None |
| --planner-belief-dim | type=int; default=29 |
| --planner-progress-dim | type=int; default=2 |
| --planner-uncertainty-dim | type=int; default=3 |
| --planner-history-dim | type=int; default=512 |

## scripts/verify_origami_comp_action_spline_norm_roundtrip.py

[Source](../scripts/verify_origami_comp_action_spline_norm_roundtrip.py)

Verify the Origami comp action-spline training target round trip: physical shard spline target -> normalized model target -> unnormalized logits/control points -> softmax widths -> reconstructed spline.

**Execution:** entry point, launched from the repository root unless the workflow says otherwise.

**Top-level APIs:** VerificationConfig, PackedNormStats, parse_args, _resolve, _load_norm_stats, _apply_norm, _apply_unnorm, _span_widths_to_centered_logits, _softmax_widths, _normalize_packed_actions, _decode_normalized_actions, _selected_shards, process_shard, _process_shard_with_progress, _drain_progress, process_all, _atomic_json, _atomic_parquet, _merge_metric_files, _serialize_config, write_summary, cleanup_scratch, main.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| _normalize.load(_download.maybe_download(str(cfg.norm_stats_dir))) |
| np.load(arrays_dir / 'actions.npy', mmap_mode='r') |
| np.load(arrays_dir / 'action_mask.npy', mmap_mode='r') |
| np.load(arrays_dir / 'state.npy', mmap_mode='r') |
| np.load(arrays_dir / 'frame_position.npy', mmap_mode='r') |
| pd.read_parquet(spec.rows_path) |
| np.load(path, mmap_mode='r') |
| np.load(target_path, allow_pickle=False) |
| np.load(episode_arrays / cfg.action_array_name, mmap_mode='r') |
| np.load(episode_arrays / cfg.state_array_name, mmap_mode='r') |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

| Source write expression |
| --- |
| temporary_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding='utf-8') |
| frame.to_parquet(temporary_path, index=False) |

| Argument | Behavior / source default |
| --- | --- |
| --config-name | type=str; default='pi05_origami_comp_action_spline' |
| --dataset-root | type=Path; default=None |
| --manifest-root | type=Path; default=None |
| --shard-root | type=Path; default=None |
| --norm-stats-dir | type=Path; default=None |
| --split | choices=('train', 'val'); default='train' |
| --action-array-name | type=str; default='action_65d.npy' |
| --state-array-name | type=str; default='state_65d.npy' |
| --num-workers | type=int; default=1 |
| --start-shard | type=int; default=0 |
| --max-shards | type=int; default=None |
| --max-rows-per-shard | type=int; default=None |
| --output-dir | type=Path; default=None |
| --progress-update-rows | type=int; default=256 |
| --anchor-state-tolerance | type=float; default=1e-06 |
| --shard-state-tolerance | type=float; default=1e-06 |
| --roundtrip-tolerance | type=float; default=0.0001 |
| --span-logit-eps | type=float; default=1e-06 |
| --keep-intermediate-error-arrays | action='store_true' |

## scripts/verify_origami_comp_action_spline_shard_reconstruction.py

[Source](../scripts/verify_origami_comp_action_spline_shard_reconstruction.py)

Exactly verify packed Origami comp action-spline shards by reconstructing absolute actions from shard control points/span widths and comparing against source action_65d.

**Execution:** entry point, launched from the repository root unless the workflow says otherwise.

**Top-level APIs:** VerificationConfig, parse_args, _resolve, _normalize_span_widths, _knot_vector_from_span_widths, _decode_packed_spline, _validate_offsets, _load_target_metadata, _selected_shards, _source_row_index, process_shard, ProgressRenderer, _process_shard_with_progress, _drain_progress, process_all, _atomic_json, _atomic_parquet, _streaming_moments, _percentile_key, _exact_distribution, _merge_metric_files, _format_distribution, _serialize_config, write_summary, cleanup_scratch, main.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| np.load(arrays_dir / 'actions.npy', mmap_mode='r') |
| np.load(arrays_dir / 'action_mask.npy', mmap_mode='r') |
| np.load(arrays_dir / 'state.npy', mmap_mode='r') |
| np.load(arrays_dir / 'frame_position.npy', mmap_mode='r') |
| np.load(values_path, mmap_mode='r+') |
| pd.read_parquet(spec.rows_path) |
| np.load(path, mmap_mode='r') |
| np.load(target_path, allow_pickle=False) |
| np.load(episode_arrays / cfg.action_array_name, mmap_mode='r') |
| np.load(episode_arrays / cfg.state_array_name, mmap_mode='r') |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

| Source write expression |
| --- |
| temporary_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding='utf-8') |
| frame.to_parquet(temporary_path, index=False) |

| Argument | Behavior / source default |
| --- | --- |
| --config-name | type=str; default='pi05_origami_comp_action_spline' |
| --dataset-root | type=Path; default=None |
| --manifest-root | type=Path; default=None |
| --shard-root | type=Path; default=None |
| --split | choices=('train', 'val'); default='train' |
| --action-array-name | type=str; default='action_65d.npy' |
| --state-array-name | type=str; default='state_65d.npy' |
| --num-workers | type=int; default=1 |
| --start-shard | type=int; default=0 |
| --max-shards | type=int; default=None |
| --max-rows-per-shard | type=int; default=None |
| --output-dir | type=Path; default=None |
| --progress-update-rows | type=int; default=256 |
| --anchor-state-tolerance | type=float; default=1e-06 |
| --shard-state-tolerance | type=float; default=1e-06 |
| --keep-intermediate-error-arrays | action='store_true' |

## scripts/verify_origami_comp_action_spline_shards.py

[Source](../scripts/verify_origami_comp_action_spline_shards.py)

Verify Origami comp action-spline shards against source videos, arrays, spline targets, and planner exports.

**Execution:** entry point, launched from the repository root unless the workflow says otherwise.

**Top-level APIs:** parse_args, _resolve, _read_rgb_frame, _read_live_sample, _compare_array, main.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| cv2.VideoCapture(str(video_path)) |
| np.load(arrays_root / 'state_65d.npy', mmap_mode='r') |
| np.load(arrays_root / settings.tactile_filename, mmap_mode='r') |
| np.load(arrays_root / settings.local_target_npz_name, allow_pickle=False) |
| np.load(planner_output_dir / settings.planner_arrays_filename, allow_pickle=False) |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

No direct artifact write site was identified statically. Follow the workflow entry point for checkpoint/export destinations; delegated helpers may perform the writes.

| Argument | Behavior / source default |
| --- | --- |
| --config-name | type=str; default='pi05_origami_comp_action_spline' |
| --dataset-root | type=Path; default=None |
| --manifest-root | type=Path; default=None |
| --shard-root | type=Path; default=None |
| --split | choices=('train', 'val'); default='train' |
| --num-samples | type=int; default=128 |
| --seed | type=int; default=1234 |
| --image-size | type=int; default=None |
| --rtol | type=float; default=1e-05 |
| --atol | type=float; default=1e-06 |
| --max-failures | type=int; default=20 |

## src/openpi/training/config.py

[Source](../src/openpi/training/config.py)

See _CONFIGS for the list of available configs.

**Execution:** library/support module or test; use the named workflow entry point.

**Top-level APIs:** AssetsConfig, DataConfig, GroupFactory, NoOpTransformFactory, ModelTransformFactory, DataConfigFactory, LehomeCameraCVDatasetSpec, FakeDataConfig, SimpleDataConfig, OrigamiVlaDataConfig, OrigamiCompActionChunkManifestBuildConfig, OrigamiCompActionChunkShardBuildConfig, OrigamiMixedSpeedShardConfig, OrigamiCompActionChunkPhase3ShardBuildConfig, OrigamiCompActionChunkDataConfig, LeRobotAlohaDataConfig, LeRobotLiberoDataConfig, LeRobotLehomeDataConfig, LeRobotLehomeRobotSplineDataConfig, LeRobotLehomeCameraCVDataConfig, LeRobotLehomeCameraCVActionChunkedDataConfig, LeRobotLehomeCameraCVMultiCoTrainDataConfig, LeRobotLehomePrecomputed16DDataConfig, RLDSDroidDataConfig, LeRobotDROIDDataConfig, LehomePPOPolicyConfig, ParamLrMultiplier, TrainConfig, cli, get_config.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| _normalize.load(_download.maybe_download(data_assets_dir)) |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

No direct artifact write site was identified statically. Follow the workflow entry point for checkpoint/export destinations; delegated helpers may perform the writes.

## src/openpi/training/data_loader.py

[Source](../src/openpi/training/data_loader.py)

Support implementation. The top-level APIs below identify its responsibilities; see the workflow README for when it is used.

**Execution:** library/support module or test; use the named workflow entry point.

**Top-level APIs:** Dataset, IterableDataset, DataLoader, TransformedDataset, IterableTransformedDataset, FakeDataset, _make_sidecar_transforms, create_torch_dataset, create_rlds_dataset, transform_dataset, transform_iterable_dataset, create_data_loader, _get_local_batch_size, _get_num_batches_for_full_pass, create_validation_data_loader, create_torch_data_loader, create_rlds_data_loader, TorchDataLoader, _stack_tree, _collate_fn, _worker_init_fn, RLDSDataLoader, DataLoaderImpl.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

No direct file/model read site was identified statically. This module receives its tensors/configuration from its caller; see the top-level API and workflow.

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

No direct artifact write site was identified statically. Follow the workflow entry point for checkpoint/export destinations; delegated helpers may perform the writes.

## src/openpi/training/optimizer.py

[Source](../src/openpi/training/optimizer.py)

Support implementation. The top-level APIs below identify its responsibilities; see the workflow README for when it is used.

**Execution:** library/support module or test; use the named workflow entry point.

**Top-level APIs:** LRScheduleConfig, CosineDecaySchedule, RsqrtDecaySchedule, OptimizerConfig, AdamW, SGD, create_optimizer.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

No direct file/model read site was identified statically. This module receives its tensors/configuration from its caller; see the top-level API and workflow.

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

No direct artifact write site was identified statically. Follow the workflow entry point for checkpoint/export destinations; delegated helpers may perform the writes.

## src/openpi/training/origami_comp_action_chunk_phase3_dataset.py

[Source](../src/openpi/training/origami_comp_action_chunk_phase3_dataset.py)

Portable logical-sample loader for completed Origami Phase-3 shards.

**Execution:** library/support module or test; use the named workflow entry point.

**Top-level APIs:** _close, _Bundle, OrigamiCompActionChunkPhase3Dataset.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| np.load(plan_path, mmap_mode='r') |
| (spec.shard_dir / _phase3.METADATA_FILENAME).read_text(encoding='utf-8') |
| np.load(path, mmap_mode='r') |
| pd.read_parquet(spec.shard_dir / _phase3.ROWS_FILENAME) |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

No direct artifact write site was identified statically. Follow the workflow entry point for checkpoint/export destinations; delegated helpers may perform the writes.

## src/openpi/training/origami_comp_action_chunk_phase3_shards.py

[Source](../src/openpi/training/origami_comp_action_chunk_phase3_shards.py)

Shared format helpers for resumable Origami Phase-3 mixed-speed shards.

**Execution:** library/support module or test; use the named workflow entry point.

**Top-level APIs:** ShardSpec, phase3_config, canonical_json, fingerprint, drop_tactile_raw_for_virtual_sample, atomic_write_json, close_memmap, flush_memmaps, phase3_array_specs, create_arrays, load_phase3_specs, physical_rows, build_virtual_plan, locate_spec.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| manifest_path.read_text(encoding='utf-8') |
| np.load(path, mmap_mode=mode) |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

| Source write expression |
| --- |
| temp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding='utf-8') |

## src/openpi/training/origami_comp_action_chunk_shards.py

[Source](../src/openpi/training/origami_comp_action_chunk_shards.py)

Support implementation. The top-level APIs below identify its responsibilities; see the workflow README for when it is used.

**Execution:** library/support module or test; use the named workflow entry point.

**Top-level APIs:** ShardSpec, _ShardBundle, estimate_row_bytes, parse_size_bytes, resolve_shard_root, settings_from_data_factory, load_shard_manifest, load_shard_specs, _row_bool, _planner_state_belief_key, _planner_feature_key, _drop_tactile_raw_input, resize_with_pad_uint8, resize_tactile_cell, split_tactile_grid, SequentialVideoReader, _safe_makedirs, create_memmap, _close_memmap, _read_planner_feature, _read_frame_index, _read_timestamps, _episode_rows_for_physical_write, make_shard_row_order, load_rows_for_shard, load_shard_rows_file, OrigamiCompActionChunkShardDataset.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| pd.read_parquet(rows_path) |
| path.read_text(encoding='utf-8') |
| cv2.VideoCapture(str(path)) |
| np.load(path, mmap_mode='r') |
| np.load(arrays_dir / 'state.npy', mmap_mode='r') |
| np.load(arrays_dir / 'tactile.npy', mmap_mode='r') |
| np.load(arrays_dir / 'actions.npy', mmap_mode='r') |
| np.load(arrays_dir / 'action_mask.npy', mmap_mode='r') |
| np.load(arrays_dir / 'sample_weight.npy', mmap_mode='r') |
| np.load(arrays_dir / 'frame_position.npy', mmap_mode='r') |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

No direct artifact write site was identified statically. Follow the workflow entry point for checkpoint/export destinations; delegated helpers may perform the writes.

## src/openpi/training/origami_comp_action_spline_shards.py

[Source](../src/openpi/training/origami_comp_action_spline_shards.py)

Support implementation. The top-level APIs below identify its responsibilities; see the workflow README for when it is used.

**Execution:** library/support module or test; use the named workflow entry point.

**Top-level APIs:** _ShardBundle, estimate_row_bytes, _drop_tactile_raw_input, _drop_tactile_image_input, extract_spline_target_sample, pack_spline_target, OrigamiCompActionSplineShardDataset.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| np.load(arrays_dir / 'state.npy', mmap_mode='r') |
| np.load(arrays_dir / 'tactile.npy', mmap_mode='r') |
| np.load(arrays_dir / 'actions.npy', mmap_mode='r') |
| np.load(arrays_dir / 'action_mask.npy', mmap_mode='r') |
| np.load(arrays_dir / 'sample_weight.npy', mmap_mode='r') |
| np.load(arrays_dir / 'frame_position.npy', mmap_mode='r') |
| np.load(arrays_dir / 'frame_index.npy', mmap_mode='r') |
| np.load(arrays_dir / 'timestamp.npy', mmap_mode='r') |
| np.load(arrays_dir / f'{IMAGE_ARRAY_PREFIX}{image_key}.npy', mmap_mode='r') |
| np.load(arrays_dir / 'tactile_deform_images.npy', mmap_mode='r') |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

No direct artifact write site was identified statically. Follow the workflow entry point for checkpoint/export destinations; delegated helpers may perform the writes.

## src/openpi/training/origami_vla_dataset.py

[Source](../src/openpi/training/origami_vla_dataset.py)

Support implementation. The top-level APIs below identify its responsibilities; see the workflow README for when it is used.

**Execution:** library/support module or test; use the named workflow entry point.

**Top-level APIs:** OrigamiVlaSettings, _ensure_path, _planner_feature_key, _read_planner_feature, _row_bool, _planner_state_belief_key, _filter_horizon_clipped_rows, load_manifest_rows, local_knots_to_span_widths, pack_spline_actions, pack_bspline_point_actions, extract_target_sample, extract_bspline_point_sample, extract_action_chunk, _EpisodeBundle, OrigamiVlaDataset.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| pd.read_parquet(path) |
| cv2.VideoCapture(str(video_path)) |
| pd.read_parquet(manifest_root / settings.manifest_train_name) |
| pd.read_parquet(manifest_root / settings.manifest_val_name) |
| np.load(arrays_root / 'state_65d.npy', mmap_mode='r') |
| np.load(arrays_root / self._settings.tactile_filename, mmap_mode='r') |
| np.load(arrays_root / 'timestamps.npy', mmap_mode='r') |
| np.load(planner_npz, allow_pickle=False) |
| np.load(cache_path, mmap_mode='r') |
| np.load(arrays_root / self._settings.action_filename, mmap_mode='r') |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

No direct artifact write site was identified statically. Follow the workflow entry point for checkpoint/export destinations; delegated helpers may perform the writes.

## src/openpi/training/origami_vla_dataset_test.py

[Source](../src/openpi/training/origami_vla_dataset_test.py)

Tests for the associated implementation, not a production preprocessing stage.

**Execution:** library/support module or test; use the named workflow entry point.

**Top-level APIs:** test_spawn_pickle_reloads_manifest_rows_in_worker.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

No direct file/model read site was identified statically. This module receives its tensors/configuration from its caller; see the top-level API and workflow.

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

No direct artifact write site was identified statically. Follow the workflow entry point for checkpoint/export destinations; delegated helpers may perform the writes.

## src/openpi/training/weight_loaders.py

[Source](../src/openpi/training/weight_loaders.py)

Support implementation. The top-level APIs below identify its responsibilities; see the workflow README for when it is used.

**Execution:** library/support module or test; use the named workflow entry point.

**Top-level APIs:** WeightLoader, NoOpWeightLoader, CompositeWeightLoader, CheckpointWeightLoader, NpzSubsetWeightLoader, OrbaxSubsetWeightLoader, PaliGemmaWeightLoader, _merge_params, _merge_subset_params.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

| Source read expression |
| --- |
| loader.load(loaded) |
| np.load(f, allow_pickle=False) |

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

No direct artifact write site was identified statically. Follow the workflow entry point for checkpoint/export destinations; delegated helpers may perform the writes.

## src/openpi/transforms.py

[Source](../src/openpi/transforms.py)

Support implementation. The top-level APIs below identify its responsibilities; see the workflow README for when it is used.

**Execution:** library/support module or test; use the named workflow entry point.

**Top-level APIs:** DataTransformFn, Group, CompositeTransform, compose, RepackTransform, InjectDefaultPrompt, SetPrompt, Normalize, Unnormalize, _span_widths_to_centered_logits_np, OrigamiSplineNormalize, OrigamiSplineUnnormalize, OrigamiBsplinePointsNormalize, OrigamiBsplinePointsUnnormalize, make_normalize_transform, make_unnormalize_transform, ResizeImages, SubsampleActions, DeltaActions, AbsoluteActions, TokenizePrompt, TokenizeFASTInputs, ExtractFASTActions, PromptFromLeRobotTask, PadStatesAndActions, flatten_dict, unflatten_dict, transform_dict, apply_tree, pad_to_dim, make_bool_mask, _assert_quantile_stats.

**Inputs:** configuration/CLI and caller arguments described below. File/config/model read sites visible in this module:

No direct file/model read site was identified statically. This module receives its tensors/configuration from its caller; see the top-level API and workflow.

**Outputs:** returned API values and any artifact writes below. Variables in these expressions resolve from the selected config/CLI; see CONFIG_REFERENCE.md for actual path keys.

No direct artifact write site was identified statically. Follow the workflow entry point for checkpoint/export destinations; delegated helpers may perform the writes.
