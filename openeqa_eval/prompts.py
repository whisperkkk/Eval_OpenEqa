"""Prompt templates.

``gpt4v.txt``, ``mmbench.txt`` and ``mmbench-extra.txt`` are copied verbatim
from the upstream OpenEQA repository (MIT, Meta Platforms) so that answers and
scores stay comparable with published numbers. ``chat.txt`` is this repo's
default for chat models that take a system/user split.
"""

from __future__ import annotations

from pathlib import Path

PROMPT_DIR = Path(__file__).resolve().parent / "prompts"

PROMPTS = ("gpt4v", "chat", "mmbench", "mmbench-extra", "blind-llm")


def load_prompt(name: str) -> str:
    if name not in PROMPTS:
        raise ValueError(f"invalid prompt {name!r}; choose from {', '.join(PROMPTS)}")
    return (PROMPT_DIR / f"{name}.txt").read_text().strip()


def split_question_prompt(name: str = "gpt4v") -> tuple[str, str]:
    """Split a QA prompt into (prefix, suffix) around the user query.

    Images are inserted between the two halves, which is where the upstream
    GPT-4V / Gemini baselines place them.
    """
    template = load_prompt(name)
    if "User Query:" in template:
        prefix, suffix = template.split("User Query:")
        return prefix, "User Query:" + suffix
    if "\nQ:" in template:
        prefix, suffix = template.rsplit("\nQ:", 1)
        return prefix, "Q:" + suffix
    raise ValueError(f"prompt {name!r} has no question placeholder")
