# OT/IT Fusion Maintenance Assistant

OT/IT Fusion Maintenance Assistant is a local-first AI pipeline for industrial predictive maintenance.

## The Problem

Industrial troubleshooting often requires engineers to cross-reference operational sensor data from OT systems with engineering manuals, maintenance records, and diagnostic procedures stored in IT or ET systems. These sources usually live in separate tools, so technicians must manually connect an alarm code or abnormal reading to the correct section of documentation. That fragmentation slows response time and increases the risk of relying on incomplete or mismatched context during maintenance decisions.

## Architecture Overview

```text
data\sensor_logs.csv
        |
        v
src\retrieve.py
  - extracts canonical error code, e.g. E-204
  - embeds query with local sentence-transformers/all-MiniLM-L6-v2
  - searches local ChromaDB
        |
        v
data\maintenance_manual.pdf section chunks
  - persisted in .\chroma_db
  - metadata includes section_reference and error_code
        |
        v
src\generate.py
  - builds grounded prompt
  - calls local Ollama llama3.2:3b
        |
        v
Pydantic TroubleshootingRecommendation
  - schema validation
  - escalation guardrails
        |
        v
src\main.py CLI output
```

## Key Design Decisions

### Local-first inference and retrieval

All inference and retrieval components run locally: Ollama serves `llama3.2:3b`, sentence-transformers generates embeddings on-device, and ChromaDB persists vectors in a local directory. This avoids sending proprietary industrial telemetry, alarm codes, or maintenance procedures to a cloud API. It also keeps the prototype usable in edge or air-gapped environments where internet access is unavailable or intentionally restricted.

### Pydantic schema validation

The LLM is required to return a `TroubleshootingRecommendation` object with deterministic fields such as `error_code`, `source_reference`, `confidence_level`, and `requires_human_escalation`. Pydantic validation prevents unstructured model prose from being treated as an operational recommendation. It also enforces the safety rule that low-confidence or uncited outputs must be escalated instead of acted on automatically.

### `exact_match` retrieval guardrail

Vector search always returns nearest neighbors, even when no truly relevant document exists. For that reason, retrieval extracts the canonical error code from both the sensor log and manual metadata, then sets `exact_match=True` only when the retrieved manual chunk's metadata error code matches the requested code. This prevents the model from citing an irrelevant nearest-neighbor section as if it were authoritative, which is the core hallucination-prevention mechanism in the demo.

### Human escalation logic

The system distinguishes between grounded recommendations and cases that require human review. If confidence is low or no valid source section exists, `requires_human_escalation` must be `true` and `escalation_reason` must be populated. This makes uncertainty explicit and routes weakly grounded outputs to a technician rather than presenting them as automatic corrective actions.

## Setup Instructions

These instructions use Windows-native PowerShell, Windows Python, and Windows-native Ollama.

1. Install Ollama for Windows from [https://ollama.com/download](https://ollama.com/download).

2. Confirm Ollama is installed and reachable:

   ```powershell
   ollama --version
   Invoke-RestMethod http://localhost:11434/api/version
   ```

3. Pull the local LLM:

   ```powershell
   ollama pull llama3.2:3b
   ollama run llama3.2:3b "Say hello in one sentence"
   ```

4. Create and activate a virtual environment from the repository workspace:

   ```powershell
   python -m venv venv
   .\venv\Scripts\activate
   ```

5. Install Python dependencies:

   ```powershell
   pip install -r .\ot-it-fusion\requirements.txt
   ```

6. Cache the local embedding model during setup:

   ```powershell
   python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
   ```

7. Ingest the maintenance manual into local ChromaDB:

   ```powershell
   cd .\ot-it-fusion
   ..\venv\Scripts\python.exe .\src\ingest.py
   ```

8. Run the CLI:

   ```powershell
   ..\venv\Scripts\python.exe .\src\main.py 0
   ```

After setup, runtime operation uses local files, local embeddings, local ChromaDB, and local Ollama only.

## Usage

Run with a row index:

```powershell
cd .\ot-it-fusion
..\venv\Scripts\python.exe .\src\main.py 0
```

Run interactively:

```powershell
cd .\ot-it-fusion
..\venv\Scripts\python.exe .\src\main.py
```

The interactive mode prompts:

```text
Enter row index (0-29):
```

## Demo Walkthrough

- Row `0` (`E-204: Bearing Overheat`): retrieves `Section 4.2`, produces a high-confidence cited recommendation, and does not require human escalation.
- Row `2` (`E-302: Lubrication Pressure Low`): retrieves `Section 4.5`, produces a high-confidence cited recommendation, and does not require human escalation.
- Row `29` (`E-999: Unmapped Diagnostic Alarm`): has no matching manual section, so retrieval returns only a nearest neighbor with `exact_match=False`; the final recommendation has low confidence, an empty citation, and mandatory human escalation. This is the primary guardrail demo.

## Future Extensions

This prototype could be extended to consume real-time sensor streams, ingest multiple manuals or maintenance records, and add richer asset metadata. In a larger industrial stack, it could act as a contextualization layer alongside platforms such as ABB Ability or Genix while preserving local control over inference and sensitive operational data.
