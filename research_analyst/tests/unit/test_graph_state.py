"""Tests for JSON-compatible LangGraph research state."""

import json

from app.graph.state import ResearchState, serialize_research_state
from app.models.research import SearchResult


def test_research_state_serializes_pydantic_models_to_json() -> None:
    state: ResearchState = {
        "original_query": "Renewable energy",
        "current_iteration": 1,
        "search_queries": ["renewable energy"],
        "search_results": [
            SearchResult(
                title="A source",
                url="https://example.com/article",
                snippet="A snippet",
                source_domain="example.com",
            )
        ],
        "extracted_content": [],
        "research_findings": [],
        "missing_information": [],
        "execution_metadata": {
            "started_at": "2025-01-15T00:00:00Z",
            "source_count": 1,
        },
    }

    serialized = serialize_research_state(state)

    assert serialized["search_results"][0]["url"] == (
        "https://example.com/article"
    )
    json.dumps(serialized)
