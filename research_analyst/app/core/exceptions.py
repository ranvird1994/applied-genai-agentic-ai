"""Application-specific exception hierarchy."""


class ResearchAgentError(Exception):
    """Base exception for expected application failures."""


class ConfigurationError(ResearchAgentError):
    """Raised when required configuration is invalid or absent."""


class LLMServiceError(ResearchAgentError):
    """Raised when an LLM request cannot be completed."""

    def __init__(
        self,
        message: str,
        *,
        response_json: object | None = None,
    ) -> None:
        super().__init__(message)
        self.response_json = response_json


class LLMTimeoutError(LLMServiceError):
    """Raised when an LLM request exceeds its configured timeout."""


class LLMResponseError(LLMServiceError):
    """Raised when an LLM response is empty or invalid."""


class PromptTemplateError(ResearchAgentError):
    """Raised when a prompt file or its variables are invalid."""


class SearchToolError(ResearchAgentError):
    """Raised when a search provider request fails."""


class SearchRateLimitError(SearchToolError):
    """Raised when a search provider rate limit is exceeded."""


class SearchAuthenticationError(SearchToolError):
    """Raised when search provider authentication fails."""


class SearchTimeoutError(SearchToolError):
    """Raised when a search provider request times out."""


class SearchInvalidResponseError(SearchToolError):
    """Raised when a search provider response is malformed."""


class ContentExtractionError(ResearchAgentError):
    """Raised when source content cannot be safely extracted."""


class UnsafeURLError(ContentExtractionError):
    """Raised when a URL is not safe to fetch."""


class AgentOutputError(ResearchAgentError):
    """Raised when an agent produces output that violates its contract."""


class TaskNotFoundError(ResearchAgentError):
    """Raised when an asynchronous task does not exist."""


class TaskNotReadyError(ResearchAgentError):
    """Raised when a task result is not ready."""


class InvalidResearchRequestError(ResearchAgentError):
    """Raised when a research request contains an unsupported value."""


class ResearchTaskFailedError(ResearchAgentError):
    """Raised when a task has failed."""
