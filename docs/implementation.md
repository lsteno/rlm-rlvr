# Implementation notes

These notes describe how the pieces in this repository fit together. The
formal description, with equations and the judge prompt, is in the thesis
(Methodology chapter and the Implementation Contracts appendix).

## Environment (`environments/rlm_rlvr`)

| Module | Role |
| --- | --- |
| `env.py` | `load_environment(...)`, the Verifiers multi-turn environment, and argument validation |
| `dataset.py` | Loads BEEG rows from Hugging Face or local parquet into question, answers, context and provenance |
| `prompt_variants.py` | System prompts: `sanjaya_text_depth1_llm_only_v1` (depth 1, no `rlm_query`) and `sanjaya_text_v1` (depth 2) |
| `repl.py` | Local Python REPL with the `context` variable and the `llm_query*`, `rlm_query*` and `FINAL_VAR` helpers |
| `runtime.py` | Recursive runtime: root and child sessions, Vertex and OpenAI-compatible subcall sessions, retries, budgets, token accounting |
| `parsing.py` | Extracts `repl` blocks and `FINAL(...)` / `FINAL_VAR(...)` answers |
| `reward.py` | Deterministic matching, LLM judge, and static or adaptive group cost shaping |
| `trace.py`, `live_trace.py` | Segment records with provenance and token IDs and counts; optional live per-sample trace files |
| `external_rlm.py` | Thin adapter over the upstream `rlms` package (prompt construction, code-block parsing, local REPL types) |

`environments/rlm_rlvr/README.md` lists every environment argument and metric.

### Action protocol

- Code goes in fenced `repl` blocks, one block per turn. The REPL output is fed
  back to the model on the next turn.
- `FINAL(literal answer)` is parsed from text outside a REPL block. It is not
  evaluated, so `FINAL(json.dumps(x))` does not work.
- `FINAL_VAR("name")` is a REPL helper that returns the value of a REPL
  variable.
- After 15 turns without a formal final answer, the harness sends a
  forced-finalization prompt. If that still produces no formal final,
  correctness is forced to zero. A correct answer that arrives only after the
  prompt gets the 0.25 penalty.

### Subcalls

- `llm_query*` subcalls are plain, non-trainable calls. In the thesis runs they
  go to Vertex `gemini-3.1-flash-lite`. `llm_query_batched` fans out over a
  thread pool.
- `rlm_query*` subcalls start a child RLM on the same local policy. Their turns
  are trainable. `rlm_query_batched` runs children serially by default, because
  the local REPL temporarily changes process-global cwd, stdout and stderr.
- Every rollout shares one budget of 50 subcalls. After each step the model
  sees `Subcall budget remaining: r/50`.
- A subcall prompt above 85% of the subcall context window is rejected with a
  REPL-visible error. It is never silently truncated.
- Judge and subcall requests are retried on 429, 5xx and resource-exhausted
  errors. Empty Vertex responses are also retried.

## Traces and token accounting

Each rollout stores a flat list of `rlm_segments` covering root turns,
recursive turns, finalize turns and plain LLM subcalls. Each segment records
parent, child and depth provenance. `is_trainable_rlm_turn` is true for root,
recursive and finalize turns, and false for plain subcalls. Prime-RL builds
training samples only from trainable segments. REPL output and subcall
responses appear in the prompt but are masked from the loss.

Token counts come from the provider's own usage fields where possible:
`usage.prompt_tokens` / `completion_tokens` for OpenAI-compatible APIs, and
`usage_metadata.*_token_count` for Vertex. Counts from the Qwen tokenizer are
the fallback. Subcall tokens are not trained on, but they are part of the cost
signal and of the efficiency metrics.

## Reward

`efficiency_penalty_mode = "adaptive_group"` implements the thesis reward:

```text
s       = mean(correct_i) over the 4 rollouts of one prompt
beta(s) = 0                                     if s <= 0.25
        = beta_max * ((s - 0.25) / 0.75)^gamma  otherwise     (beta_max = 0.15, gamma = 1)
cost_i  = min-max normalized total tokens within the group
R_i     = clip(correct_i - finalize_penalty_i - beta(s) * cost_i, -0.5, 1.0)
```

With `efficiency_penalty_applies_to = "all_rollouts"`, an expensive wrong
answer scores below a cheap wrong answer, but only once the group shows some
solvability. Solve rate and online difficulty filtering use binary
correctness, not the shaped reward. Groups where every rollout is wrong are held
out of training for 5 steps and then come back.

Evaluation uses `static_per_1k` with coefficient 0, so the eval reward is plain
correctness.

## Changes to Prime-RL (`prime-rl/`)

The vendored Prime-RL 0.4.0 has these changes for multi-turn RLM rollouts:

- **RLM trajectories:** turns flattened recursive segments into training
  samples, masking non-trainable segments (`orchestrator/rlm_trajectories.py`,
  `trace_export.py`).
- **Rollout scheduler:** bounded in-flight work, per-rollout deadlines,
  quarantining and restarting stuck environment workers, discarding stale
  completions, and per-attempt JSONL logs that separate worker runtime from
  scheduler lag (`orchestrator/scheduler.py`, `buffer.py`).
- **Background group scoring:** deferred judge and adaptive-reward scoring run
  as bounded background tasks, so the scheduler keeps vLLM fed.
- **Full-FT weight sync:** single-node NCCL broadcast to four independent vLLM
  servers on ports 8000-8003 (`entrypoints/rl.py`,
  `trainer/rl/broadcast/nccl.py`).
- **Metrics:** RLM-specific W&B metrics, covering subcall use, depth,
  finalization and cost.

Keep `orchestrator.use_token_client = false` for this environment. Recursive
rollouts use message-based chat completions.

## Design decisions

| Decision | Reason |
| --- | --- |
| Plain subcalls served by an external API | Keeps the local GPUs for the trainable policy instead of helper calls |
| Train only on RLM-owned turns | Subcall responses and REPL output are environment feedback, not policy actions |
| Provider usage fields for token counts | API subcalls return no trainable token IDs, and their own usage metadata is more accurate than re-tokenizing |
| Solve-rate-gated cost penalty | A global token penalty discourages exploration on hard prompts. Cost pressure only makes sense once a prompt is solvable. |
| Forced-finalization penalty | Without it, bare answers repeated at the turn cap could still be scored correct by the judge |
| Subcall budgets and REPL timeouts | Some rollouts over-delegated or hung. Budgets bound the cost, and timeouts keep a single rollout from stalling a training step. |
| Cooldown for all-zero groups | Hard prompts come back after 5 steps instead of being dropped for good, so they can become learnable later |
| Process workers in the trace pipeline | The local REPL mutates process-global state, so parallel generation needs processes, not threads |
| NCCL broadcast for full FT | Writing and reloading a 4B checkpoint every step is too slow |
