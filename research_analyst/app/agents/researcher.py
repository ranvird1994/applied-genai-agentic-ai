"""Researcher agent for search, extraction, and finding synthesis."""

import json
import logging

from app.agents.source_metadata import source_id_for_url
from app.core.exceptions import (
    ContentExtractionError,
    UnsafeURLError,
)
from app.models.agent_outputs import (
    ResearcherOutput,
    ResearcherResult,
    SearchQueryOutput,
    SourceMetadata,
)
from app.models.research import ResearchFinding
from app.services.llm_service import LLMService
from app.tools.content_extractor import ContentExtractor
from app.tools.web_search import SearchProvider
from app.utils.prompt_loader import PromptLoader

logger = logging.getLogger(__name__)


class Researcher:
    """Search sources and synthesize source-backed findings."""

    def __init__(
        self,
        llm: LLMService,
        search_provider: SearchProvider,
        extractor: ContentExtractor,
        prompt_loader: PromptLoader,
    ) -> None:
        self._llm = llm
        self._search_provider = search_provider
        self._extractor = extractor
        self._prompt_loader = prompt_loader

    async def research(
        self,
        research_topic: str,
        sub_question: str,
        *,
        search_query: str | None = None,
        max_results: int | None = None,
    ) -> ResearcherResult:
        """Search, extract, and synthesize findings for one sub-question."""
        if search_query is None:
            search_query = await self.generate_search_query(
                research_topic,
                sub_question,
            )

        search_results = await self._search_provider.search(
            search_query,
            max_results=max_results,
        )
        source_context: list[dict[str, object]] = []
        source_metadata: list[SourceMetadata] = []
        extracted_content = []
        known_urls: set[str] = set()

        for result in search_results:
            url = str(result.url)
            known_urls.add(url)
            source_metadata.append(
                SourceMetadata(
                    source_id=source_id_for_url(url),
                    title=result.title,
                    url=result.url,
                )
            )
            context: dict[str, object] = {
                "title": result.title,
                "url": url,
                "snippet": result.snippet,
                "publication_date": (
                    result.publication_date.isoformat()
                    if result.publication_date is not None
                    else None
                ),
                "extracted_text": "",
            }
            try:
                extracted = await self._extractor.extract(result.url)
                extracted_content.append(extracted)
                context["extracted_text"] = extracted.extracted_text
                context["extraction_status"] = extracted.extraction_status.value
                if extracted.title:
                    source_metadata[-1] = SourceMetadata(
                        source_id=source_id_for_url(url),
                        title=extracted.title,
                        url=result.url,
                    )
            except (ContentExtractionError, UnsafeURLError) as exc:
                logger.warning(
                    "Source extraction failed",
                    extra={
                        "error_type": type(exc).__name__,
                        "source_url": url,
                    },
                )
            except Exception as exc:
                logger.warning(
                    "Unexpected source extraction failure",
                    extra={
                        "error_type": type(exc).__name__,
                        "source_url": url,
                    },
                )
            source_context.append(context)

        synthesis_prompt = self._prompt_loader.load(
            "researcher",
            {
                "research_topic": research_topic,
                "subquestion": sub_question,
                "task_mode": "synthesize",
                "source_context": json.dumps(
                    source_context,
                    ensure_ascii=True,
                ),
            },
        )
        output = await self._llm.generate_structured(
            synthesis_prompt,
            ResearcherOutput,
        )

        findings: list[ResearchFinding] = []
        for finding in output.findings:
            valid_urls = [
                url
                for url in finding.supporting_source_urls
                if str(url) in known_urls
            ]
            if not valid_urls:
                continue
            findings.append(
                ResearchFinding(
                    sub_question=sub_question,
                    finding=finding.finding,
                    supporting_source_urls=valid_urls,
                    confidence=finding.confidence,
                    evidence_assessment=finding.evidence_assessment,
                )
            )

        return ResearcherResult(
            findings=findings,
            source_metadata=source_metadata,
            search_query=search_query,
            search_results=search_results,
            extracted_content=extracted_content,
        )

    async def generate_search_query(
        self,
        research_topic: str,
        sub_question: str,
    ) -> str:
        """Generate an effective query for a sub-question."""
        query_prompt = self._prompt_loader.load(
            "researcher",
            {
                "research_topic": research_topic,
                "subquestion": sub_question,
                "task_mode": "query",
                "source_context": "",
            },
        )
        query_output = await self._llm.generate_structured(
            query_prompt,
            SearchQueryOutput,
        )
        return query_output.search_query
