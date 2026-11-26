"""Score OpenEQA answers with an LLM judge (LLM-Match).

Same protocol and prompts as the official ``evaluate-predictions.py``, with
concurrency, resumability, and support for any OpenAI-compatible judge
(including Azure OpenAI and reasoning models).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from .data import Question, load_dataset
from .prompts import load_prompt
from .scoring import (
    aggregate,
    build_judge_prompt,
    parse_score,
    truncate_prediction,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="LLM-Match score OpenEQA predictions.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("results", type=Path, nargs="+", help="one or more run.py output files")
    parser.add_argument("--dataset", type=Path, default=Path("data/open-eqa-v0.json"))
    parser.add_argument("--judge-model", default="gpt-4-1106-preview", help="official judge; scores are judge-dependent")
    parser.add_argument("--base-url", help="OpenAI-compatible endpoint for the judge")
    parser.add_argument("--api-key", help="default: $OPENAI_API_KEY / $AZURE_OPENAI_API_KEY")
    parser.add_argument(
        "--azure",
        action="store_true",
        help="treat --base-url as an Azure endpoint (api-version: $AZURE_OPENAI_API_VERSION)",
    )
    parser.add_argument(
        "--reasoning-judge",
        action="store_true",
        help="judge is a reasoning model: send max_completion_tokens and no temperature/seed",
    )
    parser.add_argument("--max-tokens", type=int, default=32, help="judge output budget")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--output", type=Path, help="scores JSON (default: next to the results file)")
    parser.add_argument("--allow-missing", action="store_true", help="score a partial run (missing = 0 points)")
    parser.add_argument("--dry-run", action="store_true", help="only the first 5 predictions")
    return parser


def make_judge(args: argparse.Namespace):
    import openai

    if args.azure:
        return openai.AzureOpenAI(
            azure_endpoint=args.base_url or os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=args.api_key or os.environ["AZURE_OPENAI_API_KEY"],
            api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-12-01-preview"),
            timeout=600,
        )
    return openai.OpenAI(
        base_url=args.base_url,
        api_key=args.api_key or os.environ.get("OPENAI_API_KEY") or "EMPTY",
        timeout=600,
    )


def judge_once(client, args: argparse.Namespace, prompt: str) -> int:
    payload = {"model": args.judge_model, "messages": [{"role": "user", "content": prompt}]}
    if args.reasoning_judge:
        payload["max_completion_tokens"] = max(args.max_tokens, 2048)
    else:
        payload.update(max_tokens=args.max_tokens, temperature=0.2, seed=1234)
    output = client.chat.completions.create(**payload).choices[0].message.content
    return parse_score(output or "")


def load_predictions(paths: list[Path]) -> dict[str, dict]:
    predictions: dict[str, dict] = {}
    for path in paths:
        for record in json.loads(path.read_text()):
            predictions[record["question_id"]] = record
    return predictions


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    questions = {q.question_id: q for q in load_dataset(args.dataset)}
    predictions = load_predictions(args.results)

    unknown = set(predictions) - set(questions)
    if unknown:
        print(f"[error] {len(unknown)} predictions are not in {args.dataset}", file=sys.stderr)
        return 2
    missing = set(questions) - set(predictions)
    if missing and not args.allow_missing:
        print(
            f"[error] {len(missing)} questions have no prediction; finish the run or pass --allow-missing",
            file=sys.stderr,
        )
        return 2
    if missing:
        print(f"[warn] scoring {len(missing)} unanswered questions as 0 (clipped to 1)", file=sys.stderr)

    bases = [path.stem for path in args.results]
    name = bases[0] if len(bases) == 1 else f"{bases[0]}-merged{len(bases)}"
    args.output = args.output or args.results[0].with_name(f"{name}-metrics-{args.judge_model}.json")

    scores: dict[str, int] = json.loads(args.output.read_text()) if args.output.exists() else {}
    todo = [qid for qid in predictions if qid not in scores]
    if args.dry_run:
        todo = todo[:5]
    pending = [qid for qid in missing if qid not in scores]
    print(f"{len(predictions)} predictions, {len(scores)} scored, {len(todo)} to judge -> {args.output}")

    client = make_judge(args) if todo else None
    plain = load_prompt("mmbench")
    with_extra = load_prompt("mmbench-extra")
    lock = threading.Lock()
    failures = 0

    def score_record(question_id: str) -> tuple[str, int]:
        record = predictions.get(question_id)
        prediction = (record or {}).get("answer")
        if not prediction:
            return question_id, 1  # unanswered -> lowest mark, as upstream does for None
        question: Question = questions[question_id]
        template = with_extra if question.extra_answers else plain
        prompt = build_judge_prompt(
            template,
            question=question.question,
            answer=question.answer,
            prediction=truncate_prediction(prediction),
            extra_answers=question.extra_answers,
        )
        return question_id, judge_once(client, args, prompt)

    work = todo + pending
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(score_record, qid) for qid in work]
        for done, future in enumerate(tqdm(as_completed(futures), total=len(futures)), 1):
            try:
                question_id, mark = future.result()
            except Exception as exc:
                # Never record a guess for an unreachable judge: an unjudged
                # question is missing data, not a zero.
                failures += 1
                print(f"[judge error] {exc!r}"[:300], file=sys.stderr, flush=True)
                continue
            with lock:
                scores[question_id] = mark
                if done % 50 == 0:
                    args.output.write_text(json.dumps(scores, indent=2))

    args.output.write_text(json.dumps(scores, indent=2))
    if failures:
        print(f"[warn] {failures} judgements failed; numbers below exclude them", file=sys.stderr)

    summary = aggregate(scores, {qid: q.category for qid, q in questions.items()})
    summary["judge_model"] = args.judge_model
    summary["results"] = [str(path) for path in args.results]
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))

    print(f"scored {summary['n']} questions (judge: {args.judge_model})")
    for category, stats in summary["by_category"].items():
        print(f"  {category:28s} {stats['llm_match']:5.1f}  (n={stats['n']})")
    print(f"LLM-Match: {summary['llm_match']:.1f}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
