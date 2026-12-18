# Exploratory configs

These configs are not part of the results reported in the thesis. They are
kept for provenance: they document the bring-up runs, the pilots, and the SFT
warm-start attempts.

| Folder | What it is |
| --- | --- |
| `early/` | First RLVR configs for various GPU shapes (4x A100 80GB, 4x H200, 8x A100 40GB, 8x RTX 6000 Ada). They use the full `sanjaya_text_v1` prompt and longer flattened trajectories. `prompt_eval_qwen3_4b_inference.toml` is an inference-only config for prompt comparisons. |
| `smoke/` | Short smoke runs (2-5 steps) that checked memory and context-parallel settings before the sweep and the depth-2 run. |
| `full_ft_pilots/` | Full fine-tuning pilots at lr 1e-6 and 5e-6. The 1e-6 run barely moved the policy. The thesis reports the 1e-5 run in `configs/thesis/full_ft/`. |
| `sft/` | Supervised warm-start configs trained on teacher traces from `pipelines/rlm_traces`. See `sft/README.md`. |
