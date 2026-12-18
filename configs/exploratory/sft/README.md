# SFT warm-start configs (exploratory)

Before settling on RL from the base model, I tried warming up the policy with
supervised fine-tuning on teacher RLM traces produced by
`pipelines/rlm_traces`. I tried two formats:

1. **Conversation:** one multi-turn row per trace (curated v2).
2. **Per root turn:** one row per root decision, with the full history as the
   prompt and the next action as the target (curated v3). This is closer to the
   original RLM paper.

Both taught the REPL and finalization protocol on the surface, but neither gave
a reliable eval improvement over the base model. SFT is therefore not part of
the thesis results.

## Files

| Config | Model | Data / hardware |
| --- | --- | --- |
| `local_8xrtx6000ada_48gb_qwen3_4b_instruct_glm5_traces.toml` | Qwen3-4B-Instruct-2507 | GLM-5 traces, 8x RTX 6000 Ada |
| `local_8xrtx6000ada_48gb_qwen3_4b_instruct_curated_v2*.toml` | Qwen3-4B-Instruct-2507 | Curated v2 conversations, 8x RTX 6000 Ada (with 32k / no-activation-checkpointing variants) |
| `local_8xa100_80gb_qwen3_4b_instruct_curated_v3_per_root_turn.toml` | Qwen3-4B-Instruct-2507 | Curated v3 per-root-turn, 8x A100 80GB |
| `local_8xa100_80gb_qwen3_8b_nonthinking_curated_v3_per_root_turn.toml` | Qwen3-8B | Same data, using the non-thinking chat template |
| `local_h100x8_qwen3_4b.toml` | Qwen3-4B-Thinking-2507 | Earliest config, 8x H100 |

The datasets were private Hugging Face repos and appear as
`your-hf-user/...` placeholders. Rebuild them with
`pipelines/rlm_traces/export_sft.py`.

## Dataset contract

Datasets must load with `datasets.load_dataset(...)` and expose the Prime SFT
`prompt` / `completion` columns:

- `prompt`: system, context metadata and task messages
- `completion`: assistant REPL actions and finals, with REPL feedback as masked
  `user` messages
- loss mask: assistant messages only

Do not train on the per-turn `sft_rows.strict.jsonl` files directly. Prime masks
by message role, so assistant turns that end up inside a later prompt would be
trained on again. Plain `llm_query` subcalls are never student completions.

For Qwen3-8B, export with `--chat-template-kwargs-json '{"enable_thinking": false}'`.
The 8B config trains the 8B weights with the Qwen3-4B-Instruct non-thinking
tokenizer and template, because the hybrid 8B template injects empty thinking
markers into the assistant history.

## Running

```bash
# Generic launcher (uses local_h100x8_qwen3_4b.toml)
./scripts/sft/run_local.sh <hf-dataset> [output-dir] [wandb-run-name]

# Curated v2, then upload the latest weights/step_* to Hugging Face (needs HF_TOKEN)
cd prime-rl
../scripts/sft/run_curated_v2_with_upload.sh \
  ../configs/exploratory/sft/local_8xrtx6000ada_48gb_qwen3_4b_instruct_curated_v2.toml \
  ../outputs/rlm-rlvr-sft-curated-v2 \
  <hf-user>/<model-repo>
```

`scripts/sft/` also contains the base-vs-SFT evaluation scripts.
