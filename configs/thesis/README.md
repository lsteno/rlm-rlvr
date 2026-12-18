# Thesis training configs

These are the Prime-RL configs for the runs reported in the thesis. Every run:

- starts from `Qwen/Qwen3-4B-Instruct-2507`
- trains for 150 steps on the balanced BEEG split
  (`data/beeg_agents_balanced_35_40_25_frames40_v1`, built by
  `scripts/data/rebalance_beeg_agents_splits.py`)
- uses 64 rollouts per step (16 prompts x 4 rollouts), temperature 0.7, and
  KL coefficient `kl_tau = 1e-3`
- uses the adaptive cost reward, with `beta_max = 0.15`, `gamma = 1.0`, a
  solve-rate floor of 0.25, the penalty applied to all rollouts, and a 0.25
  forced-finalization penalty
- runs online eval every 25 steps on 64 held-out examples
- uses one 8-GPU node: GPUs 0-3 run four vLLM replicas and GPUs 4-7 run the
  trainer (`cp = 2`, `seq_len = 49152`)

> As explained in the top-level README, these files have changed slightly since
> the thesis was submitted. Use the `thesis` git tag for the exact versions.

## Runs

| Folder | Run | What varies |
| --- | --- | --- |
| `lora_sweep/` | 9 LoRA runs | rank (alpha) in {4 (8), 16 (32), 64 (128)} x lr in {5e-7, 1e-5, 1e-4}. Depth 1: the prompt has no `rlm_query`, and `max_depth = 0`. |
| `full_ft/` | 1 full fine-tune | All weights, lr 1e-5, bf16 optimizer, NCCL weight broadcast to vLLM |
| `depth2/` | 1 depth-2 ablation | LoRA r64, lr 1e-5, with recursive `rlm_query` enabled (`max_depth = 1`, `sanjaya_text_v1` prompt). The filename says `8xh100`, but the GPU split is the same 4 + 4. |

`lora_sweep/manifest.csv` lists the sweep runs in launch order. The
`*_resume_latest.toml` config resumes the r64 / lr 1e-4 run from its latest
checkpoint.

The LoRA adapters cover all attention projections and the three MLP
projections, with zero dropout. Rank 4 is not divisible by 8, so Prime-RL falls
back to non-grouped LoRA matmuls and those runs are slower than r16 and r64.

Full fine-tuning syncs the whole 4B model to the four vLLM servers over NCCL
after every step. Writing and reloading a filesystem checkpoint would be too
slow for this. The vendored `prime-rl/` splits single-node NCCL inference into
four independent vLLM servers (ports 8000-8003) for this purpose.

## Running

A single run:

```bash
cd prime-rl
set -a && source ../.env && set +a
uv run rl @ ../configs/thesis/full_ft/qwen3_4b_instruct_sanjaya_depth1_llmonly_fullft_lr1e-5_s150_8xa10080_bal35f40v1_ncclfixed_allrollouts.toml
```

The whole LoRA sweep runs sequentially through the manifest. After each run,
the launcher uploads the adapter to Hugging Face under `HF_LORA_REPO_PREFIX`:

```bash
DRY_RUN=1 scripts/train/run_rank_lr_ablation_grid.sh              # print the plan
START_INDEX=1 END_INDEX=3 scripts/train/run_rank_lr_ablation_grid.sh
```

Launcher logs go to `outputs/rlm_rank_lr_ablation_launcher_logs/`. To skip
uploads, set `UPLOAD_ADAPTERS=0`.

Logs and checkpoints are written to `outputs/<run-name>/`:

```bash
tail -f outputs/<run>/run_default/logs/orchestrator.log
tail -f outputs/<run>/logs/trainer/rank_0.log
```

## After training

```bash
# One adapter per rank, chosen from the online validation summaries
uv run --project environments/rlm_rlvr python scripts/train/select_best_lora_per_rank.py --out outputs/selected_loras.json

# Sweep summary table
uv run --project environments/rlm_rlvr python scripts/train/summarize_rank_lr_ablation.py

# Upload the full-FT checkpoint
uv run --project environments/rlm_rlvr python scripts/train/upload_full_ft_weights.py \
  --weights-path outputs/<run>/weights/step_150 --repo-id <hf-user>/<repo> --success-path outputs/<run>/upload_receipt.json
```

## Regenerating the sweep configs

`lora_sweep/` is generated from a template. To change it, edit
`scripts/train/generate_rank_lr_ablation_configs.py` and run:

```bash
uv run --project environments/rlm_rlvr python scripts/train/generate_rank_lr_ablation_configs.py
```

`environments/rlm_rlvr/tests/test_rank_lr_ablation_configs.py` checks that
the generated files and the manifest agree.
