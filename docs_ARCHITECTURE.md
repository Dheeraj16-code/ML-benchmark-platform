# ML Research & Benchmarking Platform — Architecture & 10M/Day Scale Design

## 1. System Architecture Overview

The platform separates control-plane APIs, asynchronous distributed execution, dataset storage & lineage, multi-modal model evaluation (LLM, STT, TTS), and the 8-screen researcher dashboard.

```mermaid
flowchart TB
    subgraph Client["Researcher UI (React + Vite + TypeScript)"]
        UI["8-Screen Dashboard<br/>Overview | Acquisition | Explorer | Registry<br/>Builder | Comparison | Drill-Down | Reporting"]
    end

    subgraph ControlPlane["API & Security Layer"]
        API["FastAPI Service<br/>Auth / Validation / Correlation IDs"]
        SSRF["SSRF Guard<br/>(backend/security/ssrf.py)"]
        DB[("PostgreSQL<br/>Jobs, Datasets, Lineage,<br/>Models, Runs, Logs")]
    end

    subgraph QueueAndWorkers["Distributed Execution (Celery + Redis)"]
        Broker[("Redis Broker & Result Backend<br/>task_acks_late=True")]
        W_SCRAPE["Scrape & Dataset Workers<br/>HTTPX / Playwright / HF / PyArrow"]
        W_EVAL["Benchmark & Load Workers<br/>LLM / STT / TTS + Load Tester (1,5,10,25)"]
        DLQ[("Dead-Letter Store<br/>Malformed / Poison / Failed Tasks")]
    end

    subgraph StorageAndModels["Storage & Inference Backends"]
        S3[("MinIO / S3 Object Store<br/>Raw HTML/JSON, Parquet, WAV")]
        LLM["LLMs: Ollama / Groq / OpenAI-Compat"]
        STT["STT: Faster-Whisper + ffmpeg (16kHz Mono)"]
        TTS["TTS: Edge-TTS / gTTS + STT Intelligibility"]
    end

    UI <-->|"REST / JSON / Artifacts"| API
    API --> SSRF
    API <--> DB
    API --> Broker
    Broker <--> W_SCRAPE
    Broker <--> W_EVAL
    W_SCRAPE <--> DB
    W_EVAL <--> DB
    W_SCRAPE <--> S3
    W_EVAL <--> S3
    W_SCRAPE --> DLQ
    W_EVAL --> DLQ
    W_EVAL --> LLM
    W_EVAL --> STT
    W_EVAL --> TTS
```

---

## 2. End-to-End Data & Evaluation Flow

```mermaid
sequenceDiagram
    autonumber
    participant R as Researcher / UI
    participant A as FastAPI API
    participant G as SSRF & Policy Guard
    participant Q as Redis / Celery Queue
    participant W as Worker (Scrape / Eval)
    participant P as PostgreSQL & Object Store

    R->>A: Submit Scrape / Dataset / Benchmark / Load Job
    A->>G: Validate URLs, ports, schemes & DNS targets
    G-->>A: Approved (or 400/422 SSRF rejection)
    A->>P: Persist Job / Run metadata + idempotency key
    A->>Q: Enqueue task (acks_late=True)
    Q-->>W: Dispatch task with checkpoint cursor
    loop Batch / Sample Execution
        W->>P: Check cancellation & resume from checkpoint
        W->>W: Run connector or LLM/STT/TTS adapter
        W->>P: Deduplicate (SHA-256) & persist telemetry/artifacts
    end
    W-->>P: Mark completed / isolate failures in DLQ
    R->>A: Query comparison metrics, drill-down logs & CSV/JSON export
```

---

## 3. Scaling to 10M Records/Day, 100 TB Storage & 1,000 Concurrent Requests

At **10,000,000 scraped records/day**, average ingestion is **~116 records/sec**, with burst windows easily reaching **1,000–3,000 records/sec** across crawlers, dataset imports, and **1,000 concurrent inference requests**.

### 3.1 Database Selection & Partitioning
* **PostgreSQL (Transactional Control Plane):** Retains relational integrity for `datasets`, `dataset_versions`, `registered_models`, `experiments`, `experiment_runs`, quotas, and user/API metadata. Partition large tables by `created_at` (monthly/daily range partitions) and keep per-sample `inference_logs` bounded via retention policies.
* **ClickHouse / Columnar Analytics Store (High-Volume Telemetry):** Offload high-cardinality per-request inference logs, latency histograms (`P50/P95/P99`), and load-test series to ClickHouse partitioned by `toYYYYMM(created_at)` and ordered by `(modality, model_id, created_at)` for fast sub-second aggregations across millions of rows.

### 3.2 Object Storage Strategy (100 TB Scale)
* **MinIO / S3 Tiered Layout:** Store raw payloads, immutable dataset snapshots in Apache Parquet/JSONL, and normalized 16 kHz mono WAV audio artifacts in S3-compatible object storage partitioned by `modality=<llm|stt|tts>/lang=<en|hi|hinglish>/dt=YYYY-MM-DD/version=<tag>/`.
* **Lifecycle & Compression:** Use Zstandard (`zstd`) compression on Parquet/JSONL files and lifecycle transitions from hot SSD/standard storage to infrequent-access or cold object tiers for older runs.

### 3.3 Queue, Orchestration & Horizontal Scaling
* **Decoupled Worker Pools:** Separate Celery/worker queues by workload isolation (`scrape_io`, `dataset_cpu`, `llm_gpu`, `audio_stt_tts`, `load_gen`) so heavy audio resampling or LLM calls cannot starve lightweight status polls or scrape checkpoints.
* **Idempotency & Checkpointing:** Enforce unique constraints (such as `(dataset_version, content_hash)`), persist `checkpoint_cursor` periodically, and use `task_acks_late=True` plus `task_reject_on_worker_lost=True` so crashed workers release unacknowledged tasks cleanly.

### 3.4 Backpressure, Caching & GPU Resource Scheduling
* **Backpressure & Rate Limiting:** Enforce per-domain crawl semaphores, provider-level concurrency limits/semaphores, bounded queue depths, and HTTP `429`/`503` exponential backoff with jitter when upstream providers or queues saturate.
* **Multi-Layer Caching:** Cache deterministic prompt/evaluation responses where temperature is zero and `warm_or_cold` is tracked explicitly, cache `robots.txt` and DNS/SSRF lookups with short TTLs, and reuse model weights / KV-prefix caches on inference servers.
* **GPU Scheduling & Multi-Tenant Quotas:** Route GPU-bound inference tasks to dedicated GPU worker pools (e.g., Kubernetes / KEDA autoscaling on queue depth or GPU utilization) with per-team/per-researcher token budgets, concurrency caps, and cost-per-run ceilings to prevent noisy-neighbor starvation.
