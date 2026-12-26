# Research Workflow Architecture

The research workflow is a LangGraph state machine that is independent of
FastAPI and browser concerns.

## Components

- `app/agents/` contains the planner, researcher, analyst, and report
  generator. Agents depend on the shared `LLMService` protocol.
- `app/tools/` contains replaceable search and content extraction interfaces.
- `app/tools/web_search.py` implements the Serper HTTP provider behind the
  `SearchProvider` protocol.
- `app/graph/nodes.py` contains one dependency-injected function for each
  workflow stage.
- `app/graph/workflow.py` compiles the graph and exposes `run()` and `stream()`.
- `app/graph/state.py` defines the typed state and JSON serialization helper.
- `app/services/research_service.py` owns asynchronous task submission,
  execution, status, result storage, and Markdown rendering.
- `app/api/routes/` exposes health and research endpoints.

## Workflow

```text
START -> planner -> research -> analysis -> sufficiency decision
                                      |
                                      +-> sufficient -> report -> completed -> END
                                      |
                                      +-> insufficient, iterations remain -> research
                                      |
                                      +-> maximum reached -> partial_report -> completed -> END
                                      |
                                      +-> failure -> failed -> END
```

The configured `MAX_RESEARCH_ITERATIONS` is always the upper bound. Depth
defaults are one iteration for quick research, two for standard research, and
three for deep research.

## State and provenance

The state accumulates search queries, search results, extracted content,
findings, source metadata, and execution metadata. Source URLs are retained
in findings and report citations. Search queries are normalized and deduplicated
before a new search.

Serper configuration uses `config/config.yaml` for non-secret provider,
result-count, and timeout defaults. `SERPER_API_KEY` is loaded only from the
environment. The provider sends JSON to `https://google.serper.dev/search` with
the `X-API-KEY` header and normalizes organic results into `SearchResult`.

## Progress and failure handling

Nodes append progress updates for planning, searching, extraction, analysis,
additional research, report generation, completion, and failure. `stream()`
uses LangGraph's `updates` stream mode, so callers can consume stage changes
without coupling the graph to FastAPI or the browser.

## FastAPI task lifecycle

The API accepts a research request and immediately queues an asynchronous
task. A FastAPI background task executes the workflow and updates a replaceable
task manager. The task store is single-process and in-memory for the initial
local version. It is not suitable for multiple application instances or
horizontal scaling.

The task manager interface can later be implemented by Redis or database
storage without changing API routes or workflow nodes. Task records expire
after a configured TTL and are cleaned periodically.

The API does not expose arbitrary files. Markdown downloads are rendered from
the completed in-memory `ResearchReport` and are returned with an attachment
filename derived from the task UUID.

Planner, analysis, and report failures produce a clear failed state. Individual
search or extraction failures are recorded while other sources can continue.
When useful findings exist and the iteration limit is reached, the graph
generates a partial report with an evidence limitation.
