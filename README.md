# openeqa-eval

A small, model-agnostic harness for **OpenEQA** (Embodied Question Answering,
CVPR 2024) in the *episodic memory* setting — the same protocol the official
baselines use: sample 50 frames per episode, ask a vision-language model, then
score its answer with an LLM judge (LLM-Match, 0-100).

It talks to **any OpenAI-compatible `/chat/completions` endpoint** with
multiple images per request: a local vLLM server, an OpenAI/Azure deployment,
or an internal gateway. No model code lives here, so it does not pin you to one
inference stack.

- `openeqa_eval/run.py` — predict answers, resumable, concurrent, shardable
- `openeqa_eval/evaluate.py` — LLM-Match scoring with per-category breakdown
- `scripts/download_frames.sh` — fetch the episode histories (RGB frames)

## Install

```bash
pip install -e .            # openai, pillow, tqdm
# or: pip install -r requirements.txt
```

Python 3.9+.

## Get the data

```bash
mkdir -p data
curl -LO https://raw.githubusercontent.com/facebookresearch/open-eqa/main/data/open-eqa-v0.json
mv open-eqa-v0.json data/
```

Episode histories (one directory of `*-rgb.png` per episode, ~87 GB for the full
1,636 questions):

```bash
scripts/download_frames.sh data/frames          # PARALLEL=4 by default, resumable
```

This pulls the pre-extracted frames from the `AIGeeksGroup/OpenEQA` mirror on
the Hugging Face Hub rather than the upstream Dropbox / gated ScanNet routes.
Override with `HF_DATASET=<owner/name>`. Episodes land in
`data/frames/<split>/<episode>/` with a `.done` marker, so the script can be
re-run after an interruption. A partially downloaded episode is never left
looking complete.

> Want a faster first pass? `--episodes hm3d-v0/000-hm3d-BFRyYbPCCPE` selects a
> single episode, `--limit 50` a prefix, and `--skip-missing-frames` runs on
> whatever has finished downloading.

## Serve a model

Any OpenAI-compatible server works. With vLLM:

```bash
vllm serve <model> --served-model-name my-vlm --port 8000 \
  --limit-mm-per-prompt '{"image":50,"video":0}'
```

The multi-image limit matters: OpenEQA sends 50 images per request, and most
servers default to 1.

## Run

```bash
openeqa-run --model my-vlm --base-url http://127.0.0.1:8000/v1 \
  --num-frames 50 --image-size 512 --max-tokens 128
# or: python -m openeqa_eval.run --help
```

Answers go to `results/open-eqa-v0-<model>-gpt4v[-<effort>].json`. Rerunning the
same command resumes: finished questions are skipped and **failed requests**
(`answer: null`) are retried. Every record keeps `finish_reason`, so
`"length"` flags an answer cut off by `--max-tokens` — raise the budget and
rerun before scoring those.

Useful flags:

| flag | why |
| --- | --- |
| `--num-frames 50 --image-size 512` | the official baseline setting |
| `--max-tokens` | 128 is enough for a direct answer; reasoning models need thousands |
| `--reasoning-effort low\|high\|max` | forwarded as `chat_template_kwargs.reasoning_effort` |
| `--extra-body '{"top_k":20}'` | anything else the server wants, merged into the request |
| `--prompt chat` | alternate template (see `openeqa_eval/prompts/`); `gpt4v` is the comparable one |
| `--system "..."` | system message for chat models |
| `--shard 0/4` | split the benchmark across processes or machines |
| `--workers 32` | concurrent requests |

Inline `<think …>` blocks are stripped from answers and, when the server returns
the chain separately (`reasoning_content`), it is stored in its own field — the
judge only ever sees the answer.

## Score

The automatic protocol uses an LLM judge; **the official judge is
`gpt-4-1106-preview`**, and scores depend on the judge, so keep it fixed when
comparing numbers.

```bash
export OPENAI_API_KEY=...
openeqa-evaluate results/open-eqa-v0-my-vlm-gpt4v.json --judge-model gpt-4-1106-preview

# Azure OpenAI
openeqa-evaluate results/....json --azure --base-url https://<resource>.openai.azure.com/ \
  --judge-model <deployment> --api-key "$AZURE_OPENAI_API_KEY"

# a reasoning-model judge (sends max_completion_tokens, no temperature/seed)
openeqa-evaluate results/....json --judge-model gpt-5.x --reasoning-judge
```

Output: `...-metrics-<judge>.json` (marks per question), `...-metrics-<judge>.summary.json`
(overall + per-category), and a printed summary:

```
scored 1636 questions (judge: gpt-4-1106-preview)
  attribute recognition         62.1  (n=240)
  ...
LLM-Match: 58.4
```

An unreachable judge is reported as an error and the question is left unscored —
it is never silently written as zero.

## Reference points

From the OpenEQA paper (episodic memory setting, LLM-Match):

| | score |
| --- | --- |
| Human | 86.8 |
| GPT-4V | 55.3 |
| GPT-4, blind | 33.5 |

Numbers are comparable only at the same frame count, image size, prompt and
judge.

## Layout

```
openeqa_eval/
  data.py       dataset loading, frame sampling (bit-compatible with upstream)
  images.py     frame decoding / downscaling / data URLs
  prompts.py    prompt loading
  client.py     OpenAI-compatible client, inline-think stripping
  scoring.py    LLM-Match parsing, 0-100 scaling, aggregation
  run.py        prediction CLI
  evaluate.py   judging CLI
openeqa_eval/prompts/  gpt4v / chat / mmbench / mmbench-extra / blind-llm
scripts/        download_frames.sh
tests/          python -m unittest discover tests
```

## Notes and caveats

- Frame sampling uses `np.round(np.linspace(0, n-1, k)).astype(int)`, quirks
  included, so results line up with the published baselines.
- The `gpt4v` prompt is the official one. `chat` is a small rewrite for
  instruction-tuned chat models; results are not directly comparable to the
  leaderboard.
- Scoring, not inference, is the expensive part of a full run: 1,636 judge
  calls.
- This harness covers episodic-memory EQA. Active-exploration EQA needs a
  simulator and is out of scope.

## License

MIT — see `LICENSE`. Prompt templates are from Meta's `open-eqa` (MIT); see
`NOTICE.md`.
