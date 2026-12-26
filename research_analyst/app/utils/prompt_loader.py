"""Safe loading and rendering of prompt templates from files."""

from collections.abc import Mapping
from pathlib import Path
from string import Formatter

from app.core.exceptions import PromptTemplateError


class PromptLoader:
    """Load prompt templates and validate their required variables."""

    def __init__(self, prompts_dir: Path | None = None) -> None:
        self._prompts_dir = prompts_dir or (
            Path(__file__).resolve().parents[1] / "prompts"
        )

    def load(self, name: str, variables: Mapping[str, object]) -> str:
        """Load a prompt and substitute only its declared template variables."""
        if not name or not name.replace("_", "").replace("-", "").isalnum():
            raise PromptTemplateError(f"Invalid prompt name: {name!r}")

        prompt_path = self._prompts_dir / f"{name}.txt"
        if not prompt_path.is_file():
            raise PromptTemplateError(f"Prompt file not found: {name}")

        template = prompt_path.read_text(encoding="utf-8")
        fields = self._extract_fields(template)
        missing = sorted(field for field in fields if field not in variables)
        if missing:
            raise PromptTemplateError(
                f"Missing prompt variables for {name}: {', '.join(missing)}"
            )

        try:
            return template.format_map(variables)
        except (KeyError, ValueError) as exc:
            raise PromptTemplateError(
                f"Unable to render prompt template: {name}"
            ) from exc

    def _extract_fields(self, template: str) -> set[str]:
        fields: set[str] = set()
        try:
            parsed = Formatter().parse(template)
            for _, field_name, format_spec, conversion in parsed:
                if field_name is None:
                    continue
                if not field_name.isidentifier():
                    raise PromptTemplateError(
                        "Prompt variables must be simple identifiers"
                    )
                if format_spec or conversion:
                    raise PromptTemplateError(
                        "Prompt format specifications and conversions are not allowed"
                    )
                fields.add(field_name)
        except ValueError as exc:
            raise PromptTemplateError("Invalid prompt template syntax") from exc

        return fields
