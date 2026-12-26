# Autonomous AI Research Agent

An extensible local autonomous research agent that plans research, searches the
web, extracts sources, evaluates evidence, and synthesizes source-backed
reports. This project is a local integration and quality-assurance baseline,
not a production-ready distributed service.

## Architecture

```text
Browser UI
   |
   | POST /api/research, status polling, result/download
   v
FastAPI
   |
   +-- ResearchService -> in-memory TaskManager
   |
   +-- LangGraph workflow
          |
          +-- Planner -> Researcher -> Analyst -> Report Generator
          |                |             |
          |                +-- Serper    +-- Gemini
          |                +-- httpx/BeautifulSoup
          |
          +-- Typed state and source provenance
```

See [docs/architecture.md](docs/architecture.md) and
[docs/design-decisions.md](docs/design-decisions.md) for details.

## Technology stack

- Python 3.11+
- Google Gemini API via `google-genai`
- LangGraph
- FastAPI and Uvicorn
- Pydantic and Pydantic Settings
- Serper Search API
- HTML, CSS, and Vanilla JavaScript
- Pytest
- BeautifulSoup
- httpx

## Installation

Create and activate a virtual environment, then install dependencies:

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Environment setup

Copy `.env.example` to `.env` and provide your own API keys:

```powershell
Copy-Item .env.example .env
```

Set `GEMINI_API_KEY` and `SERPER_API_KEY` in `.env`. Never commit `.env` or
share API keys. Non-secret settings have development defaults and can be
changed through environment variables.

### Gemini configuration

The Gemini service uses the official `google-genai` SDK and reads the following
values from `.env`:

- `GEMINI_API_KEY`: required API key; no default is provided
- `GEMINI_MODEL`: Gemini model name, defaulting to `gemini-3.5-flash-lite`
- `GEMINI_MODEL_OPTIONS`: comma-separated free-tier model choices shown in UI
- `GEMINI_TEMPERATURE`: generation temperature, defaulting to `0.2`
- `RESEARCH_TIMEOUT_SECONDS`: request timeout, defaulting to `120`
- `GEMINI_INPUT_COST_PER_MILLION`: optional input-token pricing estimate
- `GEMINI_OUTPUT_COST_PER_MILLION`: optional output-token pricing estimate

Do not put an API key in source code or frontend assets. Tests use mocked Gemini
responses and do not require a real API key.

## Search provider

The Serper provider sends POST requests to
`https://google.serper.dev/search` using the `X-API-KEY` header. It reads
`SERPER_API_KEY` from `.env`; the API key is never stored in YAML or frontend
code.

Create a Serper account at [serper.dev](https://serper.dev/) and obtain the
API key from your account dashboard. Serper's free-tier limits and pricing can
change, so review the current
[Serper pricing page](https://serper.dev/pricing) before using the service.

Search defaults come from `config/config.yaml`:

```yaml
search:
  provider: "serper"
  max_results: 5
  timeout_seconds: 30
```

Run the mocked Serper search test without making a paid API call:

```powershell
python -m pytest tests/unit/test_web_search.py -q
```

Search results are normalized to Pydantic `SearchResult` objects and duplicate
URLs are removed. Original Serper links, titles, snippets, positions, and
publication dates are preserved when available.

The content extractor uses `httpx` and BeautifulSoup. It validates HTTP(S)
destinations, blocks private and special-use IP addresses, and validates every
redirect before fetching. It uses `MAX_CONTENT_LENGTH` to cap extracted text.
The user agent is configurable when constructing `SafeContentExtractor`.

Tool tests use mocked Serper responses and `httpx.MockTransport`; they do not
call paid APIs or external websites.

## Research agents

The planner, researcher, analyst, and report generator agents use the shared
`LLMService` interface and file-based prompt templates. Agent outputs are
validated with Pydantic before they are passed to later stages.

The report generator attaches stable source IDs to factual claims and creates
a source registry mapping each ID to a title and URL. Unknown IDs are rejected,
so reports cannot invent citations or URLs.

Agent tests use mocked LLM, search, and extraction responses; no real API
calls are made.

## LangGraph workflow

`create_research_workflow()` builds an independently testable graph containing
planner, research, analysis, report, partial-report, completion, and failure
nodes. The workflow enforces depth-specific iteration limits and the configured
`MAX_RESEARCH_ITERATIONS`.

Use `run()` for a final state or `stream()` for LangGraph node updates and
progress-stage events. The graph does not depend on FastAPI or browser APIs.

See [docs/architecture.md](docs/architecture.md) for the workflow and state
architecture.

## FastAPI backend

Run the backend with:

```powershell
python -m uvicorn app.main:app --reload
```

The API is documented at `/docs` and `/redoc`. It exposes health, asynchronous
research submission/status/result endpoints, and Markdown download.

The initial task store is an in-memory store suitable only for a single local
application instance. It is intentionally behind a replaceable `TaskManager`
interface so Redis or database-backed storage can be added later. Tasks expire
after `TASK_TTL_SECONDS` and are periodically cleaned using
`TASK_CLEANUP_INTERVAL_SECONDS`.

API tests use a fake workflow and do not call Gemini or Serper.

## Single-page frontend

Open `http://127.0.0.1:8000` after starting Uvicorn. The page is served by
FastAPI from `app/ui/`; no separate frontend development server is required.

The frontend submits research tasks, polls status every 1.5 seconds, renders
completed reports with safe DOM text nodes, and offers Markdown download,
copy, and new-research actions. It does not use raw HTML insertion.

The frontend model selector offers the configured Gemini free-tier models.
The selected model is sent with each research request. If a request fails,
the UI suggests selecting another configured model.

## Evaluation and observability

The evaluation package provides deterministic checks and optional
LLM-as-a-judge support. Judge scores are advisory and are not ground truth.
The workflow also collects execution, source, iteration, token, cost, failure,
and report-duration metrics.

Langfuse tracing is optional and safely disabled without credentials. See
[docs/evaluation.md](docs/evaluation.md) for methodology and limitations.
An example evaluation report is available at
[reports/evaluation_example.json](reports/evaluation_example.json).

To enable Langfuse, set `LANGFUSE_ENABLED=true`, provide
`LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY`, and optionally set
`LANGFUSE_HOST`. Install the optional package with
`python -m pip install -e ".[observability]"`.

## Run the application

```powershell
python -m uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000`. FastAPI documentation is available at
`http://127.0.0.1:8000/docs`.

Example research query:

```text
Research Agentic AI adoption in banking
```

## API documentation

- `GET /api/health` - application health
- `POST /api/research` - accept a research task
- `GET /api/research/{task_id}` - status and progress
- `GET /api/research/{task_id}/result` - completed `ResearchReport`
- `GET /api/research/{task_id}/download` - completed report as Markdown

The OpenAPI schema is available at `/openapi.json`.

## Tests

Run the complete test suite with:

```powershell
python -m pytest
```

## Screenshots

Screenshots are intentionally not committed yet. Manual browser verification
should capture the empty state, running progress, completed report, and mobile
layout.

## Known limitations

- The task store is process-local and supports only one application instance.
- FastAPI background tasks are not a durable distributed queue.
- No authentication or authorization is implemented.
- DNS rebinding protection is limited by HTTPX's separate DNS resolution.
- Live Gemini, Serper, extraction, and browser behavior require manual
  verification with real credentials.
- The project has not undergone production security or load testing.
