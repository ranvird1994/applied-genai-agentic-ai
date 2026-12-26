"""Report generator agent."""

import json

from app.agents.source_metadata import source_registry_from_metadata
from app.core.exceptions import AgentOutputError
from app.models.agent_outputs import (
    AnalysisResult,
    ReportOutput,
    SourceMetadata,
)
from app.models.research import (
    ReportSection,
    ResearchFinding,
    ResearchPlan,
    ResearchReport,
)
from app.services.llm_service import LLMService
from app.utils.prompt_loader import PromptLoader


class ReportGenerator:
    """Generate a citation-aware research report."""

    def __init__(
        self,
        llm: LLMService,
        prompt_loader: PromptLoader,
    ) -> None:
        self._llm = llm
        self._prompt_loader = prompt_loader

    async def generate(
        self,
        plan: ResearchPlan,
        findings: list[ResearchFinding],
        source_metadata: list[SourceMetadata],
        *,
        analysis: AnalysisResult | None = None,
    ) -> ResearchReport:
        """Generate and validate a report with source citations."""
        try:
            registry = source_registry_from_metadata(source_metadata)
        except ValueError as exc:
            raise AgentOutputError(str(exc)) from exc

        prompt = self._prompt_loader.load(
            "report_generator",
            {
                "research_topic": plan.research_topic,
                "research_plan": plan.model_dump_json(),
                "findings": json.dumps(
                    [
                        finding.model_dump(mode="json")
                        for finding in findings
                    ],
                    ensure_ascii=True,
                ),
                "source_registry": json.dumps(
                    {
                        source_id: entry.model_dump(mode="json")
                        for source_id, entry in registry.items()
                    },
                    ensure_ascii=True,
                ),
                "evidence_sufficiency": (
                    analysis.model_dump_json()
                    if analysis is not None
                    else '{"status": "not provided"}'
                ),
            },
        )
        output = await self._llm.generate_structured(prompt, ReportOutput)
        output = self._normalize_source_ids(output, registry)

        sections: list[ReportSection] = []
        cited_ids: set[str] = set()
        all_output_ids = (
            output.executive_summary_source_ids
            + output.conclusion_source_ids
            + [
                source_id
                for section in output.sections
                for source_id in section.source_ids
            ]
        )
        unknown_ids = [
            source_id
            for source_id in all_output_ids
            if source_id not in registry
        ]
        if unknown_ids:
            raise AgentOutputError(
                "Report referenced unknown source IDs: "
                + ", ".join(sorted(set(unknown_ids)))
            )
        cited_ids.update(all_output_ids)

        for section in output.sections:
            unique_ids = list(dict.fromkeys(section.source_ids))
            cited_ids.update(unique_ids)
            sections.append(
                ReportSection(
                    heading=section.heading,
                    content=section.content,
                    source_ids=unique_ids,
                    source_urls=[
                        registry[source_id].url
                        for source_id in unique_ids
                    ],
                )
            )

        references = [
            registry[source_id].url
            for source_id in sorted(cited_ids)
        ]
        return ResearchReport(
            title=output.title,
            executive_summary=output.executive_summary,
            executive_summary_source_ids=list(
                dict.fromkeys(output.executive_summary_source_ids)
            ),
            sections=sections,
            conclusion=output.conclusion,
            conclusion_source_ids=list(
                dict.fromkeys(output.conclusion_source_ids)
            ),
            references=references,
            source_registry={
                source_id: entry
                for source_id, entry in registry.items()
            },
            limitations=output.limitations,
            research_metadata={
                "research_topic": plan.research_topic,
                "sub_question_count": len(plan.sub_questions),
                "finding_count": len(findings),
                "source_count": len(registry),
                "evidence_sufficient": (
                    analysis.is_sufficient
                    if analysis is not None
                    else None
                ),
            },
        )

    @staticmethod
    def _normalize_source_ids(
        output: ReportOutput,
        registry: dict[str, object],
    ) -> ReportOutput:
        """Drop URL-shaped or otherwise unknown IDs."""
        valid_ids = set(registry)

        def normalize(ids: list[str]) -> list[str]:
            return list(
                dict.fromkeys(
                    source_id
                    for source_id in ids
                    if source_id in valid_ids
                )
            )

        output.executive_summary_source_ids = normalize(
            output.executive_summary_source_ids
        )
        output.conclusion_source_ids = normalize(
            output.conclusion_source_ids
        )
        for section in output.sections:
            section.source_ids = normalize(section.source_ids)
        return output
