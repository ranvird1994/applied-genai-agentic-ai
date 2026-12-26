"""Small manually curated evaluation dataset."""

from pydantic import BaseModel, ConfigDict, Field


class EvaluationCase(BaseModel):
    """A curated evaluation case with human-authored expectations."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    query: str
    expected_topics: list[str] = Field(min_length=1)
    expected_source_domains: list[str] = Field(default_factory=list)
    required_sections: list[str] = Field(default_factory=list)
    required_facts: list[str] = Field(default_factory=list)


EVALUATION_DATASET: tuple[EvaluationCase, ...] = (
    EvaluationCase(
        case_id="banking-agentic-ai",
        query="Research Agentic AI adoption in banking",
        expected_topics=[
            "agentic ai",
            "banking",
            "adoption",
            "risk",
        ],
        expected_source_domains=[
            "bankofamerica.com",
            "jpmorgan.com",
        ],
        required_sections=["Executive Summary", "Conclusion"],
        required_facts=["banking adoption"],
    ),
    EvaluationCase(
        case_id="renewable-energy-costs",
        query="Compare renewable energy costs and adoption",
        expected_topics=[
            "renewable energy",
            "cost",
            "adoption",
            "solar",
        ],
        expected_source_domains=[
            "iea.org",
            "irena.org",
        ],
        required_sections=["Executive Summary", "Conclusion"],
        required_facts=["renewable energy costs"],
    ),
)
