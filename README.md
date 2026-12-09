# Distilling Caia into a 0.5B model

This is a proof of concept for Problem 2, model distillation for resource-constrained environments. Bank C's assistant, Caia, is not available, so the teacher is a stand-in: Qwen2.5-7B-Instruct answering under a 1,083-token Caia spec that I wrote and validated. I distilled it into Qwen2.5-0.5B-Instruct with token-level knowledge distillation and context distillation, then quantized the student to 4 bits.

- **Report:** [`report/report.pdf`](report/report.pdf) (14 pages)
- **Slides:** [`report/slides/caia_distillation.pptx`](report/slides/caia_distillation.pptx)

## Findings

- **Routing transfers.** The student routes 81.9% of requests correctly (±0.2 over three seeds); the teacher routes 79.1%.
- **Quality is at parity on average and split head to head.**
  - The 4-bit student recovers 96% [91, 101] of the teacher's lead over a prompted 0.5B model (97% with Claude as judge).
  - Against the teacher it wins 104, ties 89 and loses 107 of 300 comparisons.
- **The student inherits the teacher's behaviour, gaps included.**
  - Regenerating 468 training replies with the correct route raised decline recall from 0% to 54%, with 1 false decline in 3,810 other requests.
  - Urgent recall (70%) and distress escalation are weak in both models.
- **Serving cost falls.**
  - Weights shrink 33× (14.29 to 0.43 GiB) and per-token latency 6× (12 to 2 ms).
  - On one A100 the student meets the latency target at 256 concurrent sessions, the teacher at 192 with prefix caching.
- **Recommendation.** Pilot the 4-bit student as the first tier of Caia, behind guardrails, not as a replacement.

## What runs where

| Step | Needs | Time | Output |
|---|---|---|---|
| Data build from the pinned datasets | Mac | 2 min | `data/` splits and test sets, checked against frozen hashes |
| Rule checks, statistics, tables, figures, report, slides | Mac | 1 min | Every number, table and figure in the report, byte-identical |
| LLM judges (optional) | Mac, Claude Code and Codex logins | hours | `judge/` grades |
| Teacher outputs, training, quantization, test replies, load tests | 1× A100 40 GB | about 2 h | `data/teacher/`, `runs/` |

The repository contains the outputs of every GPU step (teacher outputs, each system's replies to the 3,926 test requests, load tests) and of the judges. The Mac steps therefore reproduce the whole report without a GPU. Model checkpoints are not included (4.1 GB); the GPU steps recreate them.

## 1. Reproduce the report on a Mac (no GPU)

Requirements:
- **[uv](https://docs.astral.sh/uv/) and [tectonic](https://tectonic-typesetting.github.io/):** for the Python environment and the PDF.
- **Node.js:** only for the slides.

```bash
brew install uv tectonic node
git clone https://github.com/Wei2624/caia-distillation.git
cd caia-distillation
uv sync                                      # Python 3.12 environment, pinned by uv.lock
```

### 1.1 Rule checks

The rule checks flag credential requests, claims of actions taken, spec leaks, invented specifics, wrong language and excess length. The unit tests cover them:

```bash
uv run python tests/test_checks.py           # 38/38 cases pass
```

### 1.2 Data

```bash
uv run python -m caia.prep.download          # BANKING77 and Bitext at pinned commits -> data/raw/
uv run python -m caia.prep.build_data        # splits, transfer prompts, BANKING77 and Bitext test sets
uv run python -m caia.prep.curate --verify   # every test, dev and transfer file against data/FROZEN.json
```

The behaviour and French sets come from the teacher's paraphrases and translations (GPU session 1, stored in `data/teacher/`). `curate --verify` checks them against the same frozen hashes.

Every rebuilt data file is byte-identical to the committed one, except one line in `data/MANIFEST.json`. That line records the hash of `spec/caia_spec.md`, which I revised after the data was built. The data does not depend on that file.

### 1.3 Statistics, tables, figures and the report

```bash
uv run python -m caia.stats                  # rule checks on every reply, then all statistics -> report/results.json
uv run python -m caia.report_assets          # -> report/tables/, report/figures/, report/numbers.tex, slide charts
(cd report && SOURCE_DATE_EPOCH=1796774400 tectonic report.tex)   # -> report/report.pdf
git status --short report/                   # empty: every file is identical to the committed one
```

`caia.stats` reads the replies in `runs/<system>/test.jsonl`, the grades in `judge/` and the load tests in `runs/bench/`.
- Its bootstrap and permutation tests use a fixed seed.
- The figures carry no timestamp.
- `SOURCE_DATE_EPOCH` fixes the PDF's date (9 Dec 2026).

So `results.json`, the tables, the figures and `report.pdf` rebuild byte for byte.

### 1.4 Slides (optional)

```bash
(cd report/slides && npm install && npm run build)   # -> report/slides/caia_distillation.pptx
```

### 1.5 Grade again with the LLM judges (optional)

The report's grades are in `judge/`:
- **GPT (primary judge):** `scores_codex.jsonl` and `pairwise_codex.jsonl`.
- **Claude (second judge):** `scores_claude.jsonl`, covering a random third of the replies.

Grading again needs:
- **Logins:** [Claude Code](https://docs.claude.com/en/docs/claude-code) and the [Codex CLI](https://github.com/openai/codex), both logged in.
- **Quota:** calls count against your subscription quota. A full pass takes about 350 calls per judge: GPT's pass made 350, and Claude stopped at 126 when it reached its usage limit.

LLM grades vary from run to run, so expect small differences. Grades are cached by reply content; to start from scratch, move the caches aside:

```bash
mkdir -p judge/previous && mv judge/cache_*.jsonl judge/previous/
uv run python -m caia.judge plan             # fixes the judged sets and every call's content; makes no calls
bash run/judge_codex.sh                      # GPT: pairwise, main, retest
bash run/judge.sh                            # Claude: main, pairwise, retest; GPT on the overlap set
```

Then rerun step 1.3.

## 2. Reproduce the GPU results

The GPU sessions produce the files the Mac steps read:
- the teacher's replies with their top-20 log-probs (`data/teacher/`);
- the trained and 4-bit students;
- every system's test replies (`runs/<system>/test.jsonl`);
- the load tests (`runs/bench/`).

Requirements:
- **GPU:** one NVIDIA A100 40 GB. The report used an A100 SXM4 on Lambda Cloud.
- **System:** Ubuntu 22.04 with an NVIDIA driver ≥ 570. The Lambda Stack image provides the driver, CUDA and cuDNN.
- **Disk and network:** at least 100 GB free and internet access. `infra/lambda/setup.sh` downloads about 26 GB of public models from Hugging Face and builds two uv environments in `~/venvs`:
  - `serve`: vLLM 0.32.0;
  - `train`: PyTorch 2.13, Transformers 5.21, LLM Compressor.

| Session | Queue | Queue time on the A100 |
|---|---|---|
| 1 | Teacher paraphrases of the behaviour templates, French translations, spec validation (versions A and B on 150 dev prompts), smoke tests | 5 min |
| 2 | Teacher transfer set with top-20 log-probs; T, T4, B0; learning-rate pick; S1, S2, S3, B1 × 3 seeds; S2 on SmolLM2; S5; 4-bit S2 and S3; load tests | 1 h 39 min |
| 3 | Decline fix: route-forced regeneration; S6 × 3 seeds; S3 seed 0 again as a control; 4-bit S6; load tests | 22 min |

Setup (environments and model downloads) took at most 2 minutes per session on Lambda. The three sessions used 2.99 instance-hours, US$5.95 at Lambda's US$1.99 per hour.

Sessions 2 and 3 reproduce the report's results from the committed data. Session 1 regenerates the paraphrases and translations that the frozen test sets were built from; run it only to rebuild the data from scratch.

### Option A: Lambda Cloud, driven from the Mac

1. **API key.** Create a Lambda Cloud API key and store it in the macOS Keychain with `security add-generic-password -a "$USER" -s lambda-cloud-api -w` (this prompts for the key). Alternatively, `export LAMBDA_API_KEY=...`.
2. **SSH key.** Add an SSH key to your Lambda account, then `export CAIA_SSH_KEY_FILE=~/.ssh/<private key>` (default `~/.ssh/lambda_gpu`). The script finds the key's Lambda name from the public key; set `CAIA_SSH_KEY_NAME` to choose one.
3. **Run:**

   ```bash
   bash infra/lambda/session.sh 2
   bash infra/lambda/session.sh 3
   ```

Each call:
1. Launches a 1× A100 instance through the Lambda API (SXM4, else PCIe).
2. Pushes the code and data.
3. Runs setup and the session's queue in tmux.
4. Pulls results every 10 minutes.
5. Verifies checksums after the final pull, then terminates the instance.

Keep the Mac awake and online until it finishes.

Options:
- `--attach` uses an instance you launched on the Lambda website.
- `--keep` leaves the instance running.
- `CAIA_MAX_HOURS` (default 8) is a hard cap: when reached, the script stops the queue, pulls, verifies and terminates.

### Option B: any Linux machine with an A100

```bash
git clone https://github.com/Wei2624/caia-distillation.git ~/caia    # the queues expect ~/caia
cd ~/caia
bash infra/lambda/setup.sh                    # ~/venvs/serve and ~/venvs/train, model downloads
bash run/session2.sh 2>&1 | tee logs/session-2.log
bash run/session3.sh 2>&1 | tee logs/session-3.log
```

`setup.sh` expects the Lambda Stack image. It uses `sudo` to pause automatic apt upgrades during the session. For session 1, first `export VLLM_USE_FLASHINFER_SAMPLER=0`; `infra/lambda/remote.sh` does this on Lambda, and sessions 2 and 3 set it themselves.

### After the GPU sessions

The new replies need grades before the statistics can use them. Run step 1.5 without moving the caches: only replies whose text changed are sent to the judges. Then run steps 1.3 and 1.4. With Option B, copy `runs/`, `data/teacher/`, `logs/` and `env/` to the Mac first, or run the Mac steps on the GPU machine; they need only uv and tectonic.

Decoding is greedy, and training uses fixed seeds. In session 3, retraining S3 seed 0 on a new instance reproduced its route accuracy exactly (78.91%). Bit-identical replies across GPUs, drivers and library versions are not guaranteed.

## Systems

| ID | Question it answers | Model |
|---|---|---|
| T | Reference: the Caia stand-in | Qwen2.5-7B-Instruct, full spec |
| T4 | Is quantization alone enough? | Qwen2.5-7B-Instruct-AWQ (4-bit), full spec |
| R | Are the tests mostly templates? | TF-IDF retrieval over Bitext training answers |
| B0 | Does training beat prompting? | Qwen2.5-0.5B, SmolLM2-360M; full spec, no training |
| B1 | Is a teacher needed at all? | Qwen2.5-0.5B on Bitext reference answers |
| S1 | Teacher replies or references as targets? | Qwen2.5-0.5B on teacher replies to Bitext prompts |
| S2 | Black-box KD: does coverage, tokenizer or French matter? | Qwen2.5-0.5B (and SmolLM2-360M) on all 6,659 teacher replies |
| S3 | White-box or black-box KD? | As S2, plus a KL term on the teacher's top-20 log-probs |
| S5 | Does a 3× larger student help? | Qwen2.5-1.5B, S3 recipe |
| S6 | Does repairing the transfer set fix declines? | S3 recipe, 468 rows regenerated with the gold route forced |

Folder names in `runs/`:
- `-s0`, `-s1`, `-s2` are seeds.
- `-gptq` is the 4-bit (GPTQ W4A16) version.
- `S2smol` is S2 on SmolLM2.
- `S3r-s0` is the session 3 control.

Every trained arm uses the same steps, schedule, learning rate and one-line system prompt.

## Repository layout

| Path | Contents |
|---|---|
| `report/` | `report.tex`, `report.pdf`, `results.json`, generated `numbers.tex`, `tables/`, `figures/`; `slides/` (`build_slides.js` and the deck) |
| `spec/` | The Caia spec the teacher uses (`caia_spec.md`, version A), version B with examples (rejected in session 1), routing map, 96 behaviour templates, the student's one-line prompt |
| `data/` | Splits, transfer prompts, frozen test sets (`FROZEN.json`), teacher outputs (`teacher/transfer`, with top-20 log-probs in `topk.npz`; `teacher/transfer_rc` for the decline fix), audits |
| `runs/` | One folder per system: `test.jsonl` (replies with rule flags) and `metrics.json`; `bench/` load tests; `lr/` learning-rate pick; `smoke-*` session 1 smoke tests |
| `judge/` | Judged sets, call plans, caches, grades and pairwise verdicts |
| `src/caia/` | `prep/` (download, build, curate), `teacher_tasks.py`, `train.py`, `quantize.py`, `generate.py`, `bench.py`, `checks.py`, `judge.py`, `stats.py`, `report_assets.py` |
| `run/` | GPU session queues (`session1.sh` to `session3.sh`) and judging scripts |
| `infra/` | Lambda Cloud automation (`lambda/`) and Mac ↔ GPU sync (`sync.sh`) |
| `calib/`, `logs/`, `env/` | Session 1 calibration, logs of every session and judging run, exact package versions on the GPU |
| `tests/` | Unit tests for the rule checks |

## Versions

- **GPU:** vLLM 0.32.0+cu129, PyTorch 2.13.0+cu129, Transformers 5.21, NVIDIA driver 570.148 (full lists in `env/`).
- **Mac:** Python 3.12; packages pinned in `uv.lock`.
- **Judges:**
  - gpt-6-astra via codex-cli 0.160.0, medium reasoning effort;
  - claude-sonnet-5-5 via Claude Code 2.1.337, medium effort.

## Deviations from the plan

Code comments cite sections of the project plan ("plan §8"), a working document that is not included here. The report describes the final design.

- **Credential rule v2 (8 Dec).**
  - The v1 rule flagged self-service steps such as "Confirm your new PIN." as credential requests. v2 flags a request only when the credential is to be given to Caia.
  - v2 applies to every arm; v1 is still reported as a diagnostic.
- **Primary judge.** Claude was planned as the primary judge, but stopped after a random third of the replies when the subscription's usage limit was reached. GPT then graded everything and became the primary judge; Claude's third serves as the second judge.
- **S4 (on-policy KD) was not run.** It was first in the plan's cut order.
- **S6 (decline fix) was added after session 2** showed that the students never declined. The report treats it as exploratory.
- **Load-test levels.** They were 1, 4, 16, 64, 128 and 256 concurrent sessions (plus 192 for the teacher and the 4-bit S6), not the planned 512. Arrivals were bursts, with 128 output tokens per request.

## Licenses

- **Code, spec, behaviour templates, report and slides:** MIT ([`LICENSE`](LICENSE)).
- **Data:** text from the two datasets keeps its license wherever it appears in `data/`, `runs/` and `judge/`. My changes are the splits, the filtering and the teacher's replies described in the report.
  - [BANKING77](https://huggingface.co/datasets/PolyAI/banking77) (PolyAI): [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/).
  - [Bitext Retail Banking](https://huggingface.co/datasets/bitext/Bitext-retail-banking-llm-chatbot-training-dataset) (Bitext): [CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/).
- **Models:** not redistributed. Qwen2.5-0.5B/1.5B/7B-Instruct and SmolLM2-360M-Instruct are Apache-2.0.

## Use of AI tools

I use Claude Code and Codex for this report. See Appendix A of the report.
