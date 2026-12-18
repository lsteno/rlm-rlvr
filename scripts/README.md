# Scripts

Run every script from the repository root. The Python scripts use the
environment's virtualenv:

```bash
uv run --project environments/rlm_rlvr python scripts/<folder>/<script>.py --help
```

The shell launchers locate the repo root from their own path. Their settings
are environment variables, listed at the top of each file.

## `data/` - dataset splits

| Script | Purpose |
| --- | --- |
| `rebalance_beeg_agents_splits.py` | Builds the 35/40/25 balanced train/eval parquets from `lsteno/BEEG-agents` that the thesis runs train on. |
| `prepare_train_parquet_splits.py` | Early helper that adds Qwen context token counts to a parquet, shuffles deterministically, and splits it into SFT / eval / train. |
| `build_label_hidden_oolong_splits.py`, `build_semantic_aggregation_oolong_splits.py` | Post-thesis variants of the OOLONG rows (see `configs/exploratory/README.md`). |

## `train/` - training runs and checkpoints

| Script | Purpose |
| --- | --- |
| `generate_rank_lr_ablation_configs.py` | Generates `configs/thesis/lora_sweep/` and its manifest. |
| `run_rank_lr_ablation_grid.sh` | Runs the sweep sequentially and uploads each adapter (`DRY_RUN`, `START_INDEX`, `END_INDEX`, `UPLOAD_ADAPTERS`). |
| `select_best_lora_per_rank.py` | Picks one adapter per rank by online validation pass@1. |
| `summarize_rank_lr_ablation.py` | Summary table of the sweep. |
| `upload_lora_adapter.py`, `upload_full_ft_weights.py` | Upload a LoRA adapter or a full-FT `weights/step_*` directory to Hugging Face and verify the upload. |
| `generate_depth1_h100_*.py`, `run_label_hidden_trainonce_rerun.sh` | Generate and launch the post-thesis follow-up runs in `configs/exploratory/`. |

## `eval/` - thesis evaluation

| Script | Thesis result |
| --- | --- |
| `run_final_lora_vs_fullft_pass10_with_upload.sh` | pass@k on the 452-example held-out split (10 rollouts per example) for the base model, the selected LoRA adapters and the full fine-tune. Serves each model with vLLM and shards the evaluation across GPUs. |
| `run_base_qwen4b_pass10.sh`, `run_beeg_depth2_pass10_dynamic.sh` | The same evaluation for the base model and the depth-2 adapter. |
| `run_dynamic_rlm_eval.py` | Work-stealing evaluation runner that the launchers above use. |
| `summarize_beeg_multi_model_passk.py` | pass@1/5/10, average correctness, subcall and token tables, per-family breakdowns. |
| `analyze_beeg_pass10_uncertainty.py` | Example-level bootstrap CIs (stratified by task family) and paired deltas against the base model. |
| `materialize_rlm_evals_paper.py` | Builds the 270-sample long-context benchmark (BrowseComp-Plus, LongBench v2 Code QA, OOLONG-Pairs, OOLONG TREC-coarse) in the environment's format. |
| `run_rlm_evals_paper_pass1_models.sh`, `summarize_rlm_evals_multi_model.py` | Runs pass@1 on that benchmark for every model and aggregates the scores. |
| `monitor_eval_wandb.py`, `upload_eval_results_to_hf.py` | Stream running eval results to W&B; upload result bundles to a Hugging Face dataset. |
| `make_rlm_prompt_eval_manifest.py`, `summarize_rlm_prompt_eval.py` | Fixed 100-sample stratified manifest and paired summary used to compare system prompts early on. |

The pass@10 launchers default to the lr 5e-6 full-FT pilot. For the thesis
model, set
`FULLFT_HF_REPO=lsteno/Qwen3-4B-Instruct-2507-RLM-RLVR-FullFT-lr1e-5-depth1-v1`.
Result repos that were private appear as `your-hf-user/...` and need to be set
to a repo you own (`HF_RESULTS_REPO`).

## `sft/` - SFT experiments (exploratory)

These scripts launch the SFT configs in `configs/exploratory/sft/`, upload
checkpoints, and compare the base model with the SFT models on BEEG. The
compare scripts are `run_beeg_base_vs_sft_depth1*.sh`, `run_beeg_v3_depth1_all8.sh`,
`accelerate_sft_remaining.sh` and `summarize_beeg_base_vs_sft.py`.
`watch_copy_and_terminate_pod.sh` waits for a remote SFT run to finish, copies
its logs back, and shuts down the pod.

## `infra/`

`poll_prime_gpu_availability.py` polls Prime Intellect for GPU availability
and alerts when a target shape shows up. It never creates or reserves pods.
