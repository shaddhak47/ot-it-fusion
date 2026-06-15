"""Generate and validate local Ollama troubleshooting recommendations."""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import dataclass
from typing import Any

import ollama
import pandas as pd
from pydantic import ValidationError

from retrieve import RetrievalResult, retrieve_manual_chunks
from schema import TroubleshootingRecommendation


MODEL_NAME = "llama3.2:3b"
OLLAMA_HOST = "http://localhost:11434"


@dataclass(frozen=True)
class GenerationResult:
    """Raw and validated outputs from the local generation step."""

    raw_response: str
    recommendation: TroubleshootingRecommendation
    ollama_seconds: float
    attempts: int


def strip_markdown_fences(text: str) -> str:
    """Remove common markdown code fences before JSON parsing."""
    cleaned = text.strip()
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    return cleaned


def build_prompt(sensor_row: dict[str, Any], retrieved_chunk: RetrievalResult) -> str:
    """Build a strict JSON-only prompt grounded in one retrieved manual chunk."""
    metadata = retrieved_chunk.metadata
    section_reference = metadata.get("section_reference", "")
    section_heading = metadata.get("section_heading", "")
    metadata_error_code = metadata.get("error_code", "")

    sensor_details = {
        "equipment_id": sensor_row.get("equipment_id"),
        "sensor_error_code": sensor_row.get("error_code"),
        "sensor_type": sensor_row.get("sensor_type"),
        "reading_value": sensor_row.get("reading_value"),
        "unit": sensor_row.get("unit"),
        "severity": sensor_row.get("severity"),
    }

    if retrieved_chunk.exact_match:
        grounding_rule = (
            f"The retrieved manual chunk is an exact match for {retrieved_chunk.requested_error_code}. "
            f"You may cite source_reference exactly as \"{section_reference}\" and must not cite any other section. "
            "If you set confidence_level to \"HIGH\" and use this valid source_reference, set "
            "requires_human_escalation to false and escalation_reason to null."
        )
    else:
        grounding_rule = (
            f"No matching manual section was found for {retrieved_chunk.requested_error_code}. "
            "The retrieved chunk below is only a nearest-neighbor result and is NOT an authoritative source "
            "for this sensor error. You must not invent or borrow a source_reference from it. "
            "Set confidence_level to \"LOW\", source_reference to \"\", requires_human_escalation to true, "
            "set recommended_action to a clear human-review escalation action, and explain in "
            "escalation_reason that no exact matching manual section was found."
        )

    return f"""
You are a local-only industrial predictive maintenance assistant. Generate a troubleshooting recommendation using only the provided sensor log and manual retrieval context.

Sensor log row:
{json.dumps(sensor_details, indent=2)}

Retrieval metadata:
{{
  "requested_error_code": "{retrieved_chunk.requested_error_code}",
  "exact_match": {str(retrieved_chunk.exact_match).lower()},
  "section_reference": "{section_reference}",
  "metadata_error_code": "{metadata_error_code}",
  "section_heading": "{section_heading}"
}}

Grounding rule:
{grounding_rule}

Retrieved manual chunk:
\"\"\"
{retrieved_chunk.text}
\"\"\"

Respond ONLY with valid JSON. Do not use markdown. Do not include commentary outside the JSON.
The JSON must match this schema exactly:
{{
  "error_code": "string",
  "diagnosis_summary": "string, maximum 2 sentences",
  "recommended_action": "string",
  "source_reference": "string",
  "confidence_level": "HIGH or MEDIUM or LOW",
  "requires_human_escalation": true or false,
  "escalation_reason": "string or null"
}}

Rules:
- error_code must be "{retrieved_chunk.requested_error_code}".
- diagnosis_summary must be no more than 2 sentences.
- If exact_match is true, source_reference must be "{section_reference}".
- If confidence_level is "HIGH" and source_reference is populated with a valid section, set requires_human_escalation to false and escalation_reason to null.
- If exact_match is false, source_reference must be "", confidence_level must be "LOW", requires_human_escalation must be true, recommended_action must tell the operator to escalate for manual review, and escalation_reason must be populated.
- For CRITICAL severity, human escalation may be appropriate even with a valid section, but do not escalate HIGH-confidence non-critical cases that have a valid source_reference.
""".strip()


def call_ollama(prompt: str) -> tuple[str, float]:
    """Call the local Ollama API and return response text plus elapsed seconds."""
    client = ollama.Client(host=OLLAMA_HOST)
    start = time.perf_counter()
    response = client.generate(
        model=MODEL_NAME,
        prompt=prompt,
        format="json",
        options={"temperature": 0},
    )
    elapsed = time.perf_counter() - start
    return response["response"], elapsed


def fallback_recommendation(sensor_row: dict[str, Any], reason: str) -> TroubleshootingRecommendation:
    """Return a safe escalation recommendation when model output cannot be trusted."""
    requested_error = str(sensor_row.get("error_code", "UNKNOWN"))
    error_match = re.search(r"\bE-\d{3}\b", requested_error)
    canonical_error = error_match.group(0) if error_match else requested_error
    return TroubleshootingRecommendation(
        error_code=canonical_error,
        diagnosis_summary="The local model response could not be validated against the required schema.",
        recommended_action="Escalate to a qualified technician for manual review before taking corrective action.",
        source_reference="",
        confidence_level="LOW",
        requires_human_escalation=True,
        escalation_reason=reason,
    )


def parse_and_validate(raw_response: str) -> TroubleshootingRecommendation:
    """Parse raw model JSON and validate it against the safety schema."""
    cleaned = strip_markdown_fences(raw_response)
    payload = json.loads(cleaned)
    return TroubleshootingRecommendation.model_validate(payload)


def apply_retrieval_guardrails(
    recommendation: TroubleshootingRecommendation,
    sensor_row: dict[str, Any],
    retrieved_chunk: RetrievalResult,
) -> TroubleshootingRecommendation:
    """Enforce retrieval-grounding policy after schema validation."""
    payload = recommendation.model_dump()

    if retrieved_chunk.exact_match:
        valid_source = retrieved_chunk.metadata.get("section_reference", "")
        if payload["confidence_level"] == "HIGH" and payload["source_reference"] == valid_source:
            payload["requires_human_escalation"] = False
            payload["escalation_reason"] = None
    else:
        payload.update(
            {
                "diagnosis_summary": (
                    f"No exact matching manual section was found for {retrieved_chunk.requested_error_code}. "
                    "The nearest retrieved manual chunk is not an authoritative source for this alarm."
                ),
                "recommended_action": (
                    "Escalate to a qualified human technician for manual review before taking corrective action."
                ),
                "source_reference": "",
                "confidence_level": "LOW",
                "requires_human_escalation": True,
                "escalation_reason": (
                    f"No exact matching manual section was found for {retrieved_chunk.requested_error_code}."
                ),
            }
        )

    return TroubleshootingRecommendation.model_validate(payload)


def generate_recommendation(
    sensor_row: dict[str, Any],
    retrieved_chunk: RetrievalResult,
    retry_count: int = 1,
) -> GenerationResult:
    """Generate, parse, retry once on failure, and return a validated recommendation."""
    base_prompt = build_prompt(sensor_row, retrieved_chunk)
    prompt = base_prompt
    last_raw = ""
    total_seconds = 0.0
    last_error = ""

    for attempt in range(1, retry_count + 2):
        raw_response, elapsed = call_ollama(prompt)
        last_raw = raw_response
        total_seconds += elapsed

        try:
            recommendation = parse_and_validate(raw_response)
            recommendation = apply_retrieval_guardrails(recommendation, sensor_row, retrieved_chunk)
            return GenerationResult(
                raw_response=raw_response,
                recommendation=recommendation,
                ollama_seconds=total_seconds,
                attempts=attempt,
            )
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            last_error = str(exc)
            prompt = (
                f"{base_prompt}\n\nYour previous response failed JSON parsing or schema validation. "
                f"Fix the response and return only valid JSON. Validation error:\n{last_error}"
            )

    return GenerationResult(
        raw_response=last_raw,
        recommendation=fallback_recommendation(
            sensor_row,
            "Model output failed schema validation after retries.",
        ),
        ollama_seconds=total_seconds,
        attempts=retry_count + 1,
    )


def run_demo_case(row_index: int) -> None:
    """Load one sensor row, retrieve the top chunk, and print generation outputs."""
    logs = pd.read_csv("data/sensor_logs.csv")
    sensor_row = logs.iloc[row_index].to_dict()
    retrieved = retrieve_manual_chunks(str(sensor_row["error_code"]), top_k=2)
    top_chunk = retrieved[0]
    result = generate_recommendation(sensor_row, top_chunk)

    print(f"\nRow index: {row_index}")
    print(f"Sensor error: {sensor_row['error_code']}")
    print(f"Top retrieved section: {top_chunk.metadata.get('section_reference')}")
    print(f"Top retrieved metadata error_code: {top_chunk.metadata.get('error_code')}")
    print(f"Top retrieved exact_match: {top_chunk.exact_match}")
    print(f"Ollama seconds: {result.ollama_seconds:.2f}")
    print(f"Attempts: {result.attempts}")
    print("Raw LLM response BEFORE validation:")
    print(result.raw_response)
    print("Final validated object AFTER validation:")
    print(json.dumps(result.recommendation.model_dump(), indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a local Ollama troubleshooting recommendation.")
    parser.add_argument("--row-index", type=int, required=True, help="Index from data/sensor_logs.csv")
    args = parser.parse_args()
    run_demo_case(args.row_index)


if __name__ == "__main__":
    main()
