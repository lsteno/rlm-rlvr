# Training Cost-Aware Recursive Language Models with Reinforcement Learning

Code and training configurations for the master thesis *Training Cost-Aware
Recursive Language Models with Reinforcement Learning*.

A Recursive Language Model (RLM) keeps a long input outside its context window
and works on it through a persistent Python REPL: it inspects the context,
writes code, delegates sub-problems to LLM subcalls (or to recursive copies of
itself), and commits to a final answer. This repository trains
`Qwen/Qwen3-4B-Instruct-2507` as the root policy of such an RLM with
reinforcement learning from verifiable rewards (RLVR). The reward is
cost-aware: it rewards correct answers and, once a prompt is reliably solved,
penalizes the tokens spent getting there.

| Artifact | Link |
| --- | --- |
| Trained models and dataset | [Hugging Face collection](https://huggingface.co/collections/lsteno/qwen-3-4b-rlm-rlvr) |
| Training/eval dataset | [`lsteno/BEEG-agents`](https://huggingface.co/datasets/lsteno/BEEG-agents) |
| Long-context benchmark suite | [`lsteno/RLM-Evals`](https://huggingface.co/datasets/lsteno/RLM-Evals) |
| Environment on the Prime Environments Hub | [`lsteno/rlm-rlvr`](https://app.primeintellect.ai/dashboard/environments/lsteno/rlm-rlvr) |

## Main results

Held-out split of 452 examples (aggregation, deep research, long code
understanding), 10 rollouts per example. All systems use the same harness,
prompt and verifier.

| System | pass@1 | pass@5 | pass@10 | Mean LLM subcalls | Mean LLM-subcall tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3 4B, prompt only | 22.5 | 55.0 | 66.8 | 8.68 | 139k |
| LoRA r4, lr 1e-4 | 49.7 | 73.9 | **81.0** | 2.92 | 31.6k |
| LoRA r16, lr 1e-4 | 47.0 | 66.5 | 71.7 | 1.55 | 2.2k |
| LoRA r64, lr 1e-5 | 55.3 | **75.1** | 80.8 | 3.93 | 19.3k |
| Depth-2, LoRA r64, lr 1e-5 | 53.7 | 71.0 | 76.1 | 2.99 | 20.7k |
| Full fine-tune, lr 1e-5 | **64.8** | 74.6 | 77.0 | 0.43 | 433 |

On 270 samples from BrowseComp-Plus, LongBench v2 Code QA, OOLONG-Pairs and
OOLONG TREC-coarse, rank-64 LoRA raises the aggregate score from 27.0 to 37.6.
The depth-2 policy rarely uses the recursion it is given.

## Repository layout

```text
environments/rlm_rlvr/   The RLVR environment (taskset, RLM harness, REPL, reward). Verifiers package.
prime-rl/                Vendored Prime-RL 0.4.0 with the trainer/orchestrator changes this work needs.
configs/
  thesis/                Configs for the experiments reported in the thesis.
    lora_sweep/          LoRA rank x learning-rate sweep (9 runs).
    full_ft/             Full-parameter fine-tune, lr 1e-5.
    depth2/              Depth-2 ablation (recursive sub-RLM calls enabled).
  exploratory/           Runs not reported in the thesis (see configs/exploratory/README.md).
  endpoints.toml         Model endpoint aliases used by the trace pipeline.
scripts/
  data/                  Build the local train/eval parquet splits from BEEG-agents.
  train/                 Generate sweep configs, launch the sweep, select/upload checkpoints.
  eval/                  Final pass@k evaluation, benchmark evaluation, summaries, bootstrap CIs.
  sft/, infra/           SFT experiments and GPU-availability polling (exploratory).
pipelines/rlm_traces/    Teacher-trace generation and SFT export (exploratory).
docs/                    Implementation notes and the early ablation plan.
```

## How it works

Each rollout gives the model a question while the long context lives in a REPL
variable. The model answers in fenced `repl` blocks and can call:

- `llm_query` / `llm_query_batched`: one-shot calls to an external LLM
  (Gemini 3.1 Flash-Lite via Vertex AI in the thesis runs). Their tokens count
  toward cost but are masked from the training loss.
- `rlm_query` / `rlm_query_batched`: recursive calls that run the same policy and
  harness on a child prompt. These turns are trainable. They are only enabled in
  the depth-2 ablation.
- `FINAL(...)` / `FINAL_VAR(...)`: commit to an answer.

Correctness is checked deterministically first, with an LLM judge
(`gemini-3-flash-preview`) as a fallback. The training reward for rollout *i* in
a group of 4 is

```text
R_i = clip(c_i - p_i - beta(s) * normalized_cost_i, -0.5, 1.0)
```

Here `c_i` is binary correctness and `p_i = 0.25` if the answer only came after
the forced-finalization prompt. `s` is the group's solve rate, and `beta(s)` is
0 up to `s = 0.25`, then rises linearly to 0.15 at `s = 1`. All-wrong groups
therefore get no pressure toward short wrong answers.

[docs/implementation.md](docs/implementation.md) covers the runtime, trace
format, token accounting and rollout scheduler.

## Setup

Training was run on a single node with 8x A100 80GB GPUs: 4 GPUs serve vLLM
rollout replicas and 4 run the trainer.

```bash
git clone https://github.com/lsteno/prime_run.git
cd prime_run/prime-rl
uv sync
uv pip install -e ../environments/rlm_rlvr
```

Put the credentials in a `.env` file at the repo root (git-ignored):

| Variable | Used for |
| --- | --- |
| `GOOGLE_CLOUD_PROJECT`, `GOOGLE_APPLICATION_CREDENTIALS` | Vertex AI judge and LLM subcalls. A service-account JSON is preferable to user ADC because it does not expire mid-run. |
| `WANDB_API_KEY` | Training and eval logging |
| `HF_TOKEN` | Downloading the dataset; uploading adapters, weights and eval results |
| `PRIME_API_KEY` | Prime Inference endpoints (trace pipeline only) |

## Reproducing the thesis

> **Code version.** `main` has some changes made after the thesis was
> submitted. The generated LoRA configs now send plain `llm_query` subcalls to
> the root policy instead of Gemini Flash-Lite, and the environment can
> optionally train on subcalls. The exact code and configs used in the thesis
> are at the `thesis` tag (`git checkout thesis`). That snapshot still uses the
> old directory layout (`configs/rlm_rlvr/...`, `scripts/rlm_*`).

**1. Data.** Build the balanced 35/40/25 split (aggregation / deep research /
long code) from `lsteno/BEEG-agents`:

```bash
uv run --project environments/rlm_rlvr python scripts/data/rebalance_beeg_agents_splits.py
# writes data/beeg_agents_balanced_35_40_25_frames40_v1/{train,eval}.parquet
```

**2. Training.** Launch every config from `prime-rl/`:

```bash
cd prime-rl
set -a && source ../.env && set +a
uv run rl @ ../configs/thesis/lora_sweep/qwen3_4b_instruct_sanjaya_depth1_llmonly_r064_a128_lr1e-5_s150_8xa10080_bal35f40v1.toml
```

[configs/thesis/README.md](configs/thesis/README.md) lists every run and how
to launch the whole sweep.

**3. Evaluation.** [scripts/README.md](scripts/README.md) maps each evaluation
in the thesis to the script that produces it: the pass@k comparison on the
held-out split, the bootstrap confidence intervals, and the RLM-Evals benchmark.

## Tests

```bash
uv run --project environments/rlm_rlvr --group dev pytest environments/rlm_rlvr/tests -q
```

The tests cover the environment, reward, runtime, prompts and trace pipeline.
They also check that the generated sweep configs match their manifests.

## Acknowledgements

Built on [Prime-RL](https://github.com/PrimeIntellect-ai/prime-rl) (Apache-2.0,
vendored in `prime-rl/`), [verifiers](https://github.com/PrimeIntellect-ai/verifiers),
and the RLM formulation of Zhang, Kraska and Khattab,
[*Recursive Language Models*](https://arxiv.org/abs/2512.24601) (2026).
