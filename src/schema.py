"""Pydantic schemas for validated troubleshooting recommendations."""

from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator


class TroubleshootingRecommendation(BaseModel):
    """Validated recommendation returned by the local Ollama model."""

    error_code: str
    diagnosis_summary: str = Field(
        ...,
        description="Short diagnosis summary with a maximum of two sentences.",
    )
    recommended_action: str
    source_reference: str
    confidence_level: Literal["HIGH", "MEDIUM", "LOW"]
    requires_human_escalation: bool
    escalation_reason: Optional[str] = None

    @model_validator(mode="after")
    def enforce_escalation_guardrail(self) -> "TroubleshootingRecommendation":
        """Require human review when confidence or source grounding is weak."""
        missing_source = not self.source_reference or not self.source_reference.strip()
        missing_reason = not self.escalation_reason or not self.escalation_reason.strip()

        if self.confidence_level == "LOW" or missing_source:
            if not self.requires_human_escalation:
                raise ValueError(
                    "requires_human_escalation must be True when confidence_level is "
                    "LOW or source_reference is missing."
                )
            if missing_reason:
                raise ValueError(
                    "escalation_reason must be populated when human escalation is required "
                    "because confidence is LOW or source_reference is missing."
                )

        return self
