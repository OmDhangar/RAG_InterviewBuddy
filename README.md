# Local Multi-Agent RAG System

A fully local AI-powered system for code explanation, interview question generation, and DSA practice — powered by Ollama, LangChain, and ChromaDB. Exposes a FastAPI server so external backends can call it.

---

## Architecture

```
┌──────────────────────────────────────────────────────────┐
│                    FastAPI Server                        │
│  POST /api/daily  POST /api/ingest  GET /api/health      │
└────────────────────────┬─────────────────────────────────┘
                         │
        ┌────────────────▼─────────────────┐
        │         Mode Orchestrators       │
        │  project_explain | dsa_practice  │
        └────────────────┬─────────────────┘
                         │
   ┌─────────────────────▼──────────────────────────┐
   │              Pipeline                          │
   │  Ingest → Chunk → Embed → Retrieve → Generate │
   │  → Paraphrase → Verify → Score → Sync         │
   └─────────────────────────────────────────────────┘
```

---

## Prerequisites

- Python 3.11+
- [Ollama](https://ollama.ai) running locally

---

## 1. Setup Ollama Models

```bash
# Pull required models
ollama pull qwen2.5-coder:14b-instruct-q4_K_M
ollama pull qwen2.5-coder:7b-instruct-q5_K_M
ollama pull mxbai-embed-large
ollama pull nomic-embed-text       # fallback embeddings

# Verify models are running
ollama list
```

---

## 2. Install Python Dependencies

```bash
python -m venv .venv
source .venv/bin/activate    # Linux/macOS
.venv\Scripts\activate     # Windows

pip install -r requirements.txt
```

---

## 3. Configure

```bash
cp config.local.json.example config.local.json
# Edit config.local.json with your settings
```

Key fields to edit:
- `ingest.project_dirs` — paths to your code project(s)
- `ingest.dsa_dirs` — paths to PDF/MD DSA problem files
- `pocketbase.*` — your VPS PocketBase instance (set `enabled: false` to skip sync)
- `api.api_key` — a secret key to protect the FastAPI server

---

## 4. Interactive Configuration (GUI Wizard)

Instead of editing `config.local.json` by hand, use the built-in **Tkinter GUI wizard** to visually browse and select your paths:

```bash
# Via the unified CLI (recommended)
python src/cli.py configure

# Or run the script directly
python scripts/configure.py

# Point at a different config file
python scripts/configure.py --config path/to/config.local.json
```

The wizard opens a dark-themed window where you can:

| Section | What you pick | Buttons |
|---|---|---|
| **Project Directories** | Source code folders to index | `＋ Add Folder`, `✕ Remove` |
| **DSA Directories / Files** | DSA problem folders **or** individual `.json` / `.md` files | `＋ Add Folder`, `＋ Add File`, `✕ Remove` |

Click **💾 Save & Close** to write the changes back to `config.local.json` (paths are stored relative to the project root when possible). You can also switch the config file mid-session via the **Browse…** button at the top.

> **Note:** Requires a display / desktop environment. On a headless server, edit `config.local.json` manually instead.

---

## 5. Unified CLI Reference

`src/cli.py` is the single entrypoint for all local operations. It uses Click and Rich for a polished terminal experience.

```bash
# General form
python src/cli.py [--config CONFIG] COMMAND [OPTIONS]
```

| Command | Options | Description |
|---|---|---|
| `configure` | _(none)_ | Open the interactive GUI path wizard |
| `setup` | `--mode project_explain\|dsa_practice\|both` | One-time ingest & index build |
| `ingest` | `--mode …`, `--path PATH` | Re-ingest files into the vector DB |
| `daily` | `--mode project_explain\|dsa_practice`, `--limit N` | Generate daily plan + questions (printed to terminal) |
| `serve` | `--host HOST`, `--port PORT` | Start the FastAPI server |

**Examples:**

```bash
# Build index for both modes
python src/cli.py setup --mode both

# Generate 5 DSA questions today
python src/cli.py daily --mode dsa_practice --limit 5

# Re-ingest a specific folder
python src/cli.py ingest --mode project_explain --path ./my_new_module

# Start server on a custom port
python src/cli.py serve --port 9000
```

---

## 6. Initial Indexing

```bash
# Via the unified CLI
python src/cli.py setup --mode both

# Or run scripts directly
python scripts/rag_setup.py --mode project_explain
python scripts/rag_setup.py --mode dsa_practice
```

---

## 7. Run Daily (CLI)

```bash
# Via the unified CLI (prints formatted output with colours)
python src/cli.py daily --mode project_explain --limit 10
python src/cli.py daily --mode dsa_practice --limit 10

# Or run the standalone script directly
python scripts/daily_run.py --mode project_explain
python scripts/daily_run.py --mode dsa_practice --limit 5

# Get raw JSON output (useful for piping / scripting)
python scripts/daily_run.py --mode project_explain --json
```

**`daily_run.py` flags:**

| Flag | Default | Description |
|---|---|---|
| `--mode` | `project_explain` | `project_explain` or `dsa_practice` |
| `--limit` | `10` | Max questions to generate |
| `--config` | `config.local.json` | Path to a different config file |
| `--json` | _(off)_ | Dump raw JSON instead of formatted output |

---

## 8. Start the FastAPI Server

```bash
python src/cli.py serve
# or
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```

### API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/health` | Health check |
| POST | `/api/ingest` | Trigger ingest for a mode |
| POST | `/api/daily` | Generate daily plan + questions |
| GET | `/api/questions` | List recent questions |
| POST | `/api/feedback` | Submit answer feedback |

All endpoints require header: `X-API-Key: <your_key>`

### Example Request

```bash
curl -X POST http://localhost:8000/api/daily \
  -H "Content-Type: application/json" \
  -H "X-API-Key: YOUR_API_KEY_HERE" \
  -d '{"mode": "project_explain", "limit": 10}'
```

---

## 9. PocketBase Setup (Optional VPS Sync)

1. Download [PocketBase](https://pocketbase.io) on your VPS
2. Start: `./pocketbase serve --http 0.0.0.0:8090`
3. Create collections: `code_questions`, `dsa_problems`, `reviews`
4. Update `config.local.json` with host, email, password
5. Set `pocketbase.enabled: true`

---

## Project Structure

```
.
├── config.local.json.example
├── requirements.txt
├── README.md
├── chroma_db/               # Local vector DB (auto-created)
├── backup/                  # JSON backup of embeddings
├── outbox/                  # Unsent PocketBase records
├── scripts/
│   ├── configure.py         # GUI path configuration wizard (Tkinter)
│   ├── rag_setup.py         # One-time indexing
│   └── daily_run.py         # Daily runner
├── src/
│   ├── cli.py               # CLI entrypoint
│   ├── api.py               # FastAPI app
│   ├── config.py            # Config loader
│   ├── ingest/
│   │   ├── scan.py          # File scanner + PDF extractor
│   │   └── chunker.py       # Language-aware chunker
│   ├── embeddings/
│   │   └── ollama_client.py # Ollama HTTP client (embed + generate)
│   ├── db/
│   │   └── chroma_client.py # ChromaDB wrapper
│   ├── generation/
│   │   ├── generator.py     # Plan + question generator
│   │   └── paraphrase.py    # Paraphrase agent
│   ├── verifier/
│   │   └── verifier.py      # Verifier agent
│   ├── validators/
│   │   └── static_checks.py # AST + regex lint checks
│   ├── adjudicator/
│   │   └── index.py         # Confidence scoring + decision
│   ├── sync/
│   │   └── pocketbase_sync.py
│   ├── modes/
│   │   ├── project_explain.py
│   │   └── dsa_practice.py
│   ├── utils/
│   │   ├── fs.py
│   │   └── embeddings_utils.py
│   └── schemas/
│       ├── verification_schema.json
│       └── question_schema.json
└── test-fixtures/
    ├── sample_project/
    │   └── example.js
    └── sample_dsa/
        └── problems.md
```

---

## Privacy

- All LLM inference runs locally via Ollama
- Only PocketBase sync makes external network calls (configurable, off by default)
- No telemetry, no cloud APIs
- Secrets stored in `config.local.json` (git-ignored)