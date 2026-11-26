"""LLM-Match scoring, mirroring the official OpenEQA evaluation.

Protocol (``evaluate-predictions.py`` upstream): an LLM judge reads the
question, gold answer, (extra answers,) and the prediction, and returns an
integer 1-5. The reported number is ``mean(100 * (clip(s, 1, 5) - 1) / 4)``.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Mapping

SCORE_MIN, SCORE_MAX = 1, 5


def parse_score(output: str, tag: str = "Your mark:") -> int:
    """Pull the 1-5 mark out of a judge response.

    Judges are chatty: they may return ``5``, ``Your mark: 5``, or a sentence
    with the tag in the middle. Anything else raises, so a judge that stopped
    emitting marks cannot be mistaken for a model that scores zero.
    """
    text = (output or "").strip()
    if text.isdigit():
        return int(text)
    start = text.find(tag)
    if start == -1:
        raise ValueError(f"no {tag!r} in judge output: {text[:200]!r}")
    tail = text[start + len(tag) :]
    digits = ""
    for char in tail.lstrip():
        if char.isdigit():
            digits += char
        elif digits:
            break
    if not digits:
        raise ValueError(f"no integer after {tag!r} in judge output: {text[:200]!r}")
    return int(digits)


def truncate_prediction(prediction: str) -> str:
    """Drop anything after the last period, as the official script does.

    Baseline models sometimes append reasoning or examples after the answer;
    the judge should only see the answer sentence.
    """
    end = prediction.rfind(".")
    if 0 <= end < len(prediction) - 1:
        return prediction[: end + 1]
    return prediction


def score_to_100(scores: Iterable[float]) -> list[float]:
    """Map 1-5 marks onto the 0-100 scale used in the paper."""
    return [100.0 * (min(max(s, SCORE_MIN), SCORE_MAX) - SCORE_MIN) / (SCORE_MAX - SCORE_MIN) for s in scores]


def mean_score(scores: Iterable[float]) -> float:
    values = list(scores)
    if not values:
        raise ValueError("no scores to aggregate")
    return sum(score_to_100(values)) / len(values)


def aggregate(scores: Mapping[str, int], categories: Mapping[str, str]) -> dict[str, object]:
    """Overall plus per-category means; ``scores`` is question_id -> mark."""
    by_category: dict[str, list[float]] = defaultdict(list)
    for question_id, mark in scores.items():
        by_category[categories.get(question_id, "unknown")].append(mark)
    return {
        "n": len(scores),
        "llm_match": mean_score(scores.values()),
        "by_category": {
            name: {"n": len(marks), "llm_match": mean_score(marks)}
            for name, marks in sorted(by_category.items())
        },
    }


def build_judge_prompt(template: str, *, question: str, answer: str, prediction: str, extra_answers=None) -> str:
    return template.format(
        question=question,
        answer=answer,
        prediction=prediction,
        extra_answers=list(extra_answers) if extra_answers else [],
    )
