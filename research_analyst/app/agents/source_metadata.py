"""Helpers for stable source IDs and report source registries."""

from hashlib import sha256

from app.models.agent_outputs import SourceMetadata
from app.models.research import SourceRegistryEntry


def source_id_for_url(url: str) -> str:
    """Create a stable, non-reversible citation ID for a URL."""
    digest = sha256(url.encode("utf-8")).hexdigest()[:12]
    return f"source-{digest}"


def source_registry_from_metadata(
    metadata: list[SourceMetadata],
) -> dict[str, SourceRegistryEntry]:
    """Build a source registry from validated source metadata."""
    registry: dict[str, SourceRegistryEntry] = {}
    for source in metadata:
        entry = SourceRegistryEntry(title=source.title, url=source.url)
        existing = registry.get(source.source_id)
        if existing is not None and existing != entry:
            raise ValueError(
                f"Conflicting metadata for source ID: {source.source_id}"
            )
        registry[source.source_id] = entry
    return registry
