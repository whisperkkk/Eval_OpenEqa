"""Run a vision-language model over OpenEQA and save answers.

The only assumptions about the model are: an OpenAI-compatible
``/chat/completions`` endpoint, multiple images per request, and text back.
Everything specific to a deployment goes through flags, so the same script runs
against a local vLLM server, a hosted API, or an internal gateway.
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

from .client import ChatClient, build_messages
from .data import (
    Question,
    filter_questions,
    load_dataset,
    missing_episodes,
    select_frames,
)
from .images import load_scaled_frame, to_data_url
from .prompts import split_question_prompt


def parse_shard(value: str) -> tuple[int, int]:
    try:
        index, count = (int(part) for part in value.split("/"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected INDEX/COUNT, e.g. 0/4") from exc
    if not 0 <= index < count:
        raise argparse.ArgumentTypeError(f"index must be in [0, {count})")
    return index, count


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Answer OpenEQA questions with a vision-language model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    data = parser.add_argument_group("data")
    data.add_argument("--dataset", type=Path, default=Path("data/open-eqa-v0.json"))
    data.add_argument("--frames-directory", type=Path, default=Path("data/frames"))
    data.add_argument(
        "--num-frames",
        type=int,
        default=50,
        help="frames sampled uniformly per episode (0 = every frame)",
    )
    data.add_argument("--image-size", type=int, default=512, help="longest side in pixels (0 = keep original)")
    data.add_argument("--categories", nargs="+", help="only these question categories")
    data.add_argument("--episodes", nargs="+", help="only these episode histories")
    data.add_argument("--limit", type=int, help="stop after N questions")
    data.add_argument("--shard", type=parse_shard, help="INDEX/COUNT split for parallel runs")
    data.add_argument("--skip-missing-frames", action="store_true", help="skip episodes not downloaded yet")
    data.add_argument(
        "--prompt",
        default="gpt4v",
        help="prompt template in prompts/ (gpt4v matches the official baselines)",
    )
    data.add_argument("--system", help="optional system message, e.g. for chat models")

    model = parser.add_argument_group("model")
    model.add_argument("--model", required=True, help="model name as the server knows it")
    model.add_argument("--base-url", help="e.g. http://127.0.0.1:8000/v1 (default: OpenAI)")
    model.add_argument("--api-key", help="default: $OPENAI_API_KEY, else EMPTY (local servers)")
    model.add_argument("--max-tokens", type=int, default=128, help="answer budget (raise for reasoning models)")
    model.add_argument("--temperature", type=float, default=0.0)
    model.add_argument(
        "--reasoning-effort",
        help="passed as chat_template_kwargs.reasoning_effort (vLLM servers that support it)",
    )
    model.add_argument(
        "--extra-body",
        help='JSON merged into every request body, e.g. \'{"top_k": 20, "chat_template_kwargs": {...}}\'',
    )
    model.add_argument("--timeout", type=float, default=3600.0, help="seconds per request")
    model.add_argument(
        "--reasoning-field",
        default="reasoning_content",
        help="response field holding a separate chain of thought, if any",
    )

    run = parser.add_argument_group("run")
    run.add_argument("--workers", type=int, default=32, help="concurrent requests")
    run.add_argument("--output", type=Path, help="results JSON (default: results/<model>-<prompt>.json)")
    run.add_argument("--no-resume", action="store_true", help="ignore and overwrite an existing output file")
    run.add_argument("--dry-run", action="store_true", help="only the first 5 questions")
    return parser


def default_output(args: argparse.Namespace) -> Path:
    suffix = f"-{args.reasoning_effort}" if args.reasoning_effort else ""
    safe_model = args.model.replace("/", "_")
    return Path("results") / f"{args.dataset.stem}-{safe_model}-{args.prompt}{suffix}.json"


def load_existing(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    records = json.loads(path.read_text())
    return {record["question_id"]: record for record in records}


def write_results(path: Path, questions: list[Question], results: dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = [results[q.question_id] for q in questions if q.question_id in results]
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(ordered, indent=2, ensure_ascii=False))
    os.replace(tmp, path)


def answer_question(client: ChatClient, question: Question, args: argparse.Namespace, prefix: str, suffix: str):
    frames = select_frames(args.frames_directory, question.episode_history, args.num_frames or None)
    image_urls = [to_data_url(load_scaled_frame(path, args.image_size)) for path in frames]
    messages = build_messages(prefix, suffix.format(question=question.question), image_urls, args.system)
    completion = client.complete(messages, max_tokens=args.max_tokens, temperature=args.temperature)
    return completion


def needs_run(record: dict | None) -> bool:
    """Whether a stored record should be re-requested.

    Two cases qualify: a failed request (``answer`` is None), and a record whose
    answer is empty *and* hit the token limit — a reasoner can spend the whole
    budget inside its chain of thought, leaving nothing once the chain is
    stripped. A legitimately empty answer with ``finish_reason == "stop"`` is
    kept, so a model that genuinely declines is not hammered forever.
    """
    if record is None:
        return True
    if record.get("answer") is None:
        return True
    return record.get("answer") == "" and record.get("finish_reason") == "length"


def build_record(question: Question, completion, args: argparse.Namespace) -> dict:
    record = {
        "question_id": question.question_id,
        "answer": completion.text,
        "category": question.category,
        "episode_history": question.episode_history,
        "finish_reason": completion.finish_reason,
    }
    if completion.reasoning:
        record[args.reasoning_field] = completion.reasoning
    return record


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.output = args.output or default_output(args)
    third_party = json.loads(args.extra_body) if args.extra_body else None

    questions = load_dataset(args.dataset)
    questions = filter_questions(
        questions,
        categories=args.categories,
        episodes=args.episodes,
        limit=args.limit,
        shard=args.shard,
    )
    if args.dry_run:
        questions = questions[:5]

    if args.skip_missing_frames:
        missing = set(missing_episodes(questions, args.frames_directory))
        if missing:
            kept = [q for q in questions if q.episode_history not in missing]
            print(
                f"skipping {len(missing)} episode(s) without frames "
                f"({len(questions) - len(kept)} questions); rerun once data is complete",
                file=sys.stderr,
            )
            questions = kept

    results = {} if args.no_resume else load_existing(args.output)
    # Failed requests, and answers that were cut off before any text survived,
    # are retried; genuinely empty answers are kept.
    todo = [q for q in questions if needs_run(results.get(q.question_id))]
    truncated = sum(1 for r in results.values() if r.get("finish_reason") == "length")
    print(
        f"{len(questions)} questions, {len(questions) - len(todo)} done, {len(todo)} to run -> {args.output}"
        + (f" ({truncated} previous answers hit the token limit)" if truncated else "")
    )
    if not todo:
        return 0

    client = ChatClient(
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
        timeout=args.timeout,
        extra_body=third_party,
        reasoning_effort=args.reasoning_effort,
        reasoning_field=args.reasoning_field,
    )
    prefix, suffix = split_question_prompt(args.prompt)
    lock = threading.Lock()
    stats = {"failed": 0, "length": 0}

    def work(question: Question):
        try:
            return question, answer_question(client, question, args, prefix, suffix), None
        except Exception as exc:  # keep the run alive; the record is retried next time
            return question, None, exc

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(work, q) for q in todo]
        for done, future in enumerate(tqdm(as_completed(futures), total=len(futures)), 1):
            question, completion, error = future.result()
            with lock:
                if completion is None:
                    stats["failed"] += 1
                    print(f"[failed] {question.question_id}: {error!r}"[:400], file=sys.stderr, flush=True)
                else:
                    stats["length"] += completion.finish_reason == "length"
                    results[question.question_id] = build_record(question, completion, args)
                if done % 20 == 0:
                    write_results(args.output, questions, results)

    write_results(args.output, questions, results)
    print(f"saved {len(results)} answers; failed={stats['failed']} truncated={stats['length']}")
    return 1 if stats["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
