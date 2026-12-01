# ML-benchmark-platform
Full-stack AI research and benchmarking platform for multi-source data acquisition, dataset versioning, async execution, and LLM, STT, and TTS evaluation
# Full-Stack AI Research & Benchmarking Platform

An open, self-hostable full-stack platform for multi-source data acquisition, dataset versioning and lineage, LLM/STT/TTS model benchmarking, failure recovery, and concurrency load testing (`1, 5, 10, 25`). All reported benchmark and load numbers come from live execution—never hardcoded mock scores.

## Tech Stack & Why Each Was Chosen
- **Frontend:** React + Vite + TypeScript — fast local build and 8-screen research dashboard without heavy framework overhead.
- **Backend API:** Python + FastAPI — async/sync HTTP endpoints, Pydantic validation, and OpenAPI schema generation.
- **Task Queue & Broker:** Celery + Redis — durable background job execution, late acks (`task_acks_late=True`), retries, and task revocation/cancellation.
- **Relational Store & Analytical Processing:** PostgreSQL + SQLAlchemy + Pandas + PyArrow + Hugging Face `datasets` — structured job/dataset/run metadata paired with columnar/tabular filtering, deduplication, and format export (`jsonl`, `json`, `csv`, `parquet`).
- **Acquisition & Audio Tooling:** HTTPX, BeautifulSoup, Playwright, `jiwer`, and `ffmpeg` — handles static pages, JS-rendered pages, API endpoints, WER/CER scoring, and mono 16 kHz WAV audio normalization.
- **Deployment:** Docker & Docker Compose — single-command local orchestration (`postgres`, `redis`, `backend`, `worker`, `frontend`).

## Quick Start (Docker Compose)
1. Copy `.env.example` to `.env`.
2. Start all services:
   ```bash
   docker compose up --build
