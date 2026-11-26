"""Dataset and frame handling.

Nothing here is OpenEQA-specific beyond the on-disk layout: a JSON list of
questions and one directory of RGB frames per episode history.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

FRAME_GLOB = "*-rgb.png"


@dataclass(frozen=True)
class Question:
    question_id: str
    question: str
    answer: str
    category: str
    episode_history: str
    extra_answers: tuple[str, ...] | None = None


def load_dataset(path: str | Path) -> list[Question]:
    """Load ``open-eqa-v0.json`` into question records (order preserved)."""
    raw = json.loads(Path(path).read_text())
    questions = []
    for item in raw:
        extra = item.get("extra_answers")
        questions.append(
            Question(
                question_id=item["question_id"],
                question=item["question"],
                answer=item["answer"],
                category=item.get("category", "unknown"),
                episode_history=item["episode_history"],
                extra_answers=tuple(extra) if extra else None,
            )
        )
    return questions


def episode_dir(frames_dir: str | Path, episode_history: str) -> Path:
    return Path(frames_dir) / episode_history


def list_frames(frames_dir: str | Path, episode_history: str) -> list[Path]:
    """All RGB frames of one episode, sorted by name."""
    folder = episode_dir(frames_dir, episode_history)
    return sorted(folder.glob(FRAME_GLOB))


def sample_indices(num_available: int, num_frames: int) -> list[int]:
    """Uniform frame indices, bit-compatible with the official baselines.

    Upstream does ``np.round(np.linspace(0, n - 1, k)).astype(int)`` — note the
    round-then-truncate quirk, reproduced here so numbers stay comparable.
    """
    if num_available <= 0:
        raise ValueError("episode has no frames")
    if num_frames < 1:
        raise ValueError("num_frames must be >= 1")
    if num_frames == 1:
        return [0]
    if num_frames >= num_available:
        return list(range(num_available))
    step = (num_available - 1) / (num_frames - 1)
    return [min(int(round(i * step)), num_available - 1) for i in range(num_frames)]


def select_frames(
    frames_dir: str | Path,
    episode_history: str,
    num_frames: int | None = None,
) -> list[Path]:
    """Frames to feed a model for one episode.

    Raises ``FileNotFoundError`` with the expected directory in the message, so
    a partially downloaded dataset is obvious instead of silently scoring low.
    """
    frames = list_frames(frames_dir, episode_history)
    if not frames:
        raise FileNotFoundError(
            f"no {FRAME_GLOB} under {episode_dir(frames_dir, episode_history)} "
            "(is the episode history downloaded? see scripts/download_frames.sh)"
        )
    if num_frames is None:
        return frames
    return [frames[i] for i in sample_indices(len(frames), num_frames)]


def missing_episodes(questions: Iterable[Question], frames_dir: str | Path) -> list[str]:
    """Episodes referenced by the dataset that have no frames on disk yet."""
    seen: dict[str, None] = {}
    for q in questions:
        if q.episode_history not in seen and not list_frames(frames_dir, q.episode_history):
            seen[q.episode_history] = None
    return list(seen)


def filter_questions(
    questions: Sequence[Question],
    *,
    categories: Sequence[str] | None = None,
    episodes: Sequence[str] | None = None,
    limit: int | None = None,
    shard: tuple[int, int] | None = None,
) -> list[Question]:
    """Apply category / episode / size / shard filters, in that order."""
    out = list(questions)
    if categories:
        wanted = set(categories)
        out = [q for q in out if q.category in wanted]
    if episodes:
        wanted_ep = set(episodes)
        out = [q for q in out if q.episode_history in wanted_ep]
    if shard:
        index, count = shard
        out = [q for i, q in enumerate(out) if i % count == index]
    if limit is not None:
        out = out[:limit]
    return out
