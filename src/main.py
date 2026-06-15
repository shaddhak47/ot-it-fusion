"""CLI entrypoint for the local OT/IT fusion prototype."""

from __future__ import annotations

import argparse
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from generate import OLLAMA_HOST, generate_recommendation
from retrieve import retrieve_manual_chunks


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SENSOR_LOG_PATH = PROJECT_ROOT / "data" / "sensor_logs.csv"

console = Console()


def check_ollama() -> str:
    """Fail fast if the local Ollama server is not reachable."""
    url = f"{OLLAMA_HOST}/api/version"
    request = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            body = response.read().decode("utf-8")
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(
            f"Ollama is not reachable at {OLLAMA_HOST}. Start Ollama and confirm localhost:11434 is running."
        ) from exc
    return body


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Local-first OT/IT predictive maintenance assistant demo."
    )
    parser.add_argument(
        "row_index",
        nargs="?",
        type=int,
        help="Row index from data\\sensor_logs.csv. If omitted, an interactive prompt is shown.",
    )
    return parser.parse_args()


def choose_row_index(logs: pd.DataFrame, requested_index: int | None) -> int:
    """Use the CLI row index or prompt interactively when omitted."""
    max_index = len(logs) - 1
    if requested_index is None:
        raw = input(f"Enter row index (0-{max_index}): ").strip()
        try:
            requested_index = int(raw)
        except ValueError as exc:
            raise ValueError(f"Row index must be an integer between 0 and {max_index}.") from exc

    if requested_index < 0 or requested_index > max_index:
        raise IndexError(f"Row index {requested_index} is out of range. Use 0-{max_index}.")

    return requested_index


def build_sensor_table(row_index: int, sensor_row: dict[str, Any]) -> Table:
    table = Table(title=f"Sensor Log Row {row_index}", box=box.SIMPLE_HEAVY)
    table.add_column("Field", style="cyan", no_wrap=True)
    table.add_column("Value", style="white")

    for key in [
        "timestamp",
        "equipment_id",
        "sensor_type",
        "error_code",
        "reading_value",
        "unit",
        "severity",
    ]:
        table.add_row(key, str(sensor_row.get(key, "")))

    return table


def build_retrieval_table(top_chunk: Any) -> Table:
    metadata = top_chunk.metadata
    table = Table(title="Retrieval Grounding", box=box.SIMPLE_HEAVY)
    table.add_column("Field", style="cyan", no_wrap=True)
    table.add_column("Value", style="white")
    table.add_row("requested_error_code", top_chunk.requested_error_code)
    table.add_row("exact_match", str(top_chunk.exact_match))
    table.add_row("section_reference", str(metadata.get("section_reference", "")))
    table.add_row("metadata_error_code", str(metadata.get("error_code", "")))
    table.add_row("section_heading", str(metadata.get("section_heading", "")))
    return table


def build_recommendation_table(recommendation: Any) -> Table:
    table = Table(title="Validated Recommendation", box=box.ROUNDED)
    table.add_column("Schema Field", style="cyan", no_wrap=True)
    table.add_column("Validated Value", style="white")

    payload = recommendation.model_dump()
    for key in [
        "error_code",
        "diagnosis_summary",
        "recommended_action",
        "source_reference",
        "confidence_level",
        "requires_human_escalation",
        "escalation_reason",
    ]:
        table.add_row(key, str(payload.get(key)))

    return table


def run(row_index: int | None) -> None:
    version_body = check_ollama()
    console.print(f"[green]Ollama reachable at {OLLAMA_HOST}[/green] {version_body}")

    logs = pd.read_csv(SENSOR_LOG_PATH)
    selected_index = choose_row_index(logs, row_index)
    sensor_row = logs.iloc[selected_index].to_dict()

    console.print(build_sensor_table(selected_index, sensor_row))

    retrieved_chunks = retrieve_manual_chunks(str(sensor_row["error_code"]), top_k=2)
    if not retrieved_chunks:
        raise RuntimeError("No retrieval results returned from ChromaDB.")

    top_chunk = retrieved_chunks[0]
    console.print(build_retrieval_table(top_chunk))

    generation = generate_recommendation(sensor_row, top_chunk)

    console.print(
        Panel(
            f"[bold]Local inference time:[/bold] {generation.ollama_seconds:.2f} seconds\n"
            f"[bold]Model attempts:[/bold] {generation.attempts}",
            title="On-Device Ollama",
            border_style="green",
        )
    )
    console.print(build_recommendation_table(generation.recommendation))


def main() -> None:
    args = parse_args()
    try:
        run(args.row_index)
    except Exception as exc:
        console.print(f"[red]Error:[/red] {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
