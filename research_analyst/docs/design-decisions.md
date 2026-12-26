# Design Decisions

## Modular boundaries

The application separates configuration, domain models, agents, tools,
LangGraph nodes, task management, API routes, and browser assets. This keeps
SDK-specific code behind interfaces and allows the workflow to be tested
without FastAPI or a browser.

## Pydantic validation

Pydantic models validate all domain objects and structured LLM output. The
system rejects malformed output before it reaches a later workflow stage.
Pydantic Settings loads environment-specific configuration and keeps secrets
out of business logic.

## Prompt files

All LLM prompts reside in `app/prompts/`. A strict prompt loader validates
simple template variables and rejects unsafe format specifications. Agents
never embed prompt text in Python code.

## Official SDKs

The project uses `google-genai` for Gemini and HTTPX for Serper.
The shared `LLMService`, `SearchProvider`, and `ContentExtractor` protocols
allow implementations to be replaced without changing agents.

## LangGraph workflow

LangGraph is used only for orchestration. Nodes are dependency-injected
functions that operate on a typed state. The graph enforces depth-specific
iteration limits and a configured global maximum. Additional research loops
are bounded and search queries are deduplicated.

## Task management

The initial task manager is in-memory and process-local. It is suitable for
one local application instance only. The `TaskManager` protocol allows Redis,
database, or other durable storage to replace it later.

FastAPI background tasks execute research asynchronously. This is a simple
local execution mechanism, not a distributed queue or durable job system.

## Source provenance and citations

Search results retain URLs and metadata. The researcher filters LLM findings
against URLs actually collected by the search provider. The report generator
uses stable source IDs and rejects unknown IDs. A report source registry maps
every citation ID to a title and URL.

## SSRF protection

The extractor accepts only HTTP and HTTPS URLs, rejects credentials and
localhost destinations, resolves hostnames, and blocks private, loopback,
link-local, multicast, unspecified, and reserved addresses. Redirect targets
are validated before fetching.

DNS resolution is performed before an HTTP request, but DNS rebinding remains
a limitation of the current HTTPX-based implementation. Production deployment
would require transport-level DNS pinning or an egress proxy.

## Frontend security

The frontend uses `textContent`, `createElement`, and validated HTTP(S) links.
It does not use raw HTML insertion. API keys are never returned to or stored by
the browser.

## Current limitations

This is a local application, not a production-ready distributed system.
Known limitations include process-local task storage, no durable queue,
no authentication or authorization, no distributed rate limiting, and
DNS-rebinding risk in the extractor. Tests pass without real paid API calls,
so live Gemini, Serper, and browser behavior still require manual verification.
