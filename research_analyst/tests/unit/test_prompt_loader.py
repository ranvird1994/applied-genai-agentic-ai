"""Tests for file-based prompt loading."""

from pathlib import Path

import pytest

from app.core.exceptions import PromptTemplateError
from app.utils.prompt_loader import PromptLoader


def test_loads_prompt_and_substitutes_variables() -> None:
    loader = PromptLoader()

    prompt = loader.load(
        "planner",
        {
            "research_topic": "AI safety",
            "research_depth": "standard",
            "max_subquestions": 5,
        },
    )

    assert "AI safety" in prompt
    assert "Maximum number of subquestions: 5" in prompt


def test_missing_prompt_variable_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "example.txt").write_text(
        "Topic: {topic}\n",
        encoding="utf-8",
    )
    loader = PromptLoader(tmp_path)

    with pytest.raises(PromptTemplateError, match="topic"):
        loader.load("example", {})


def test_unsafe_prompt_variable_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "example.txt").write_text(
        "Topic: {topic.__class__}\n",
        encoding="utf-8",
    )
    loader = PromptLoader(tmp_path)

    with pytest.raises(PromptTemplateError, match="simple identifiers"):
        loader.load("example", {"topic": "AI"})
