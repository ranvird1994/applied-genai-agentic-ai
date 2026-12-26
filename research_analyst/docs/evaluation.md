# Agent Evaluation and Observability

## Evaluation methodology

Evaluation uses a small, manually curated dataset in
`app/evaluation/evaluation_dataset.py`. Each case defines a research query,
expected topics, expected source domains, required report sections, and required
facts. The dataset is intentionally small and is not a benchmark or ground truth.

The evaluator calculates deterministic checks for:

- Research relevance: query/topic overlap.
- Research coverage: expected-topic coverage.
- Source quality: expected source-domain overlap.
- Citation correctness: citation IDs and URLs map to collected sources.
- Report completeness: required sections and facts are present.
- Factual consistency: not assessed without an optional LLM judge.

An optional LLM-as-a-judge can provide advisory scores for all six criteria.
Judge scores are explicitly marked as non-ground-truth and are not a substitute
for human review or source-level verification.

## Execution metrics

The workflow collects:

- Research execution duration
- Unique search query count
- Retrieved source count
- Successfully extracted source count
- Research iteration count
- Prompt, completion, total, and cached token counts
- Estimated model cost from configurable per-million-token pricing
- Tool failure count
- Report generation duration

Metrics are attached to workflow execution metadata and serialized with the
state. Token usage is provider metadata when available. Cost estimates are
configuration-based estimates, not provider invoices.

## Optional Langfuse tracing

Langfuse tracing is disabled unless `LANGFUSE_ENABLED=true` and both
`LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are configured. Missing
credentials or an unavailable optional package safely produce no-op traces.

Trace metadata contains only workflow stages and execution metrics. Queries,
prompts, report content, API keys, and secrets are not sent to tracing.

## Limitations

- Deterministic checks cannot prove semantic factual accuracy.
- Source-domain overlap does not prove source authority or truth.
- Citation correctness verifies mapping to collected URLs, not claim-level
  support.
- LLM-as-a-judge scores are advisory and can be biased or inconsistent.
- The curated dataset is too small for statistical claims.
- Live provider metadata and pricing can change; cost estimates should be
  reviewed against provider billing.
