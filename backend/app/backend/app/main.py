import os
import time
import uuid
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.celery_app import celery_app
from app.config import settings
from app.datasets.manager import DatasetImportConfig, DatasetManager
from app.db import Base, engine, get_db
from app.execution.reliability_and_load import FailureScenarioRunner, LoadBenchmarkRunner, LoadTestConfig
from app.logging_utils import get_logger
from app.models import BenchmarkRun, DatasetVersion, JobRecord, ScrapedRecord
from app.tasks import run_demo_job

logger = get_logger("api.main", settings.log_level)

os.makedirs("data/processed", exist_ok=True)

app = FastAPI(title="ML Research & Benchmarking Platform API", version="0.3.1")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/media", StaticFiles(directory="data/processed"), name="media")


@app.on_event("startup")
def on_startup() -> None:
    Base.metadata.create_all(bind=engine)


def verify_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    if settings.app_env.lower() == "production" and x_api_key != settings.api_key:
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


class JobCreateRequest(BaseModel):
    job_type: str = Field(..., min_length=1)
    idempotency_key: Optional[str] = None
    payload: Dict[str, Any] = Field(default_factory=dict)


class DatasetImportRequest(BaseModel):
    name: str
    version: str = "v1"
    modality: str = "llm"
    source_type: str = "local_file"
    source_location: str
    required_fields: Optional[List[str]] = None
    allowed_languages: Optional[List[str]] = None
    transformations: Optional[List[str]] = None
    is_synthetic: bool = False
    sample_size: Optional[int] = None
    random_seed: int = 42
    hf_split: str = "train"
    parent_dataset_id: Optional[str] = None


class BenchmarkRunRequest(BaseModel):
    run_name: Optional[str] = None
    modality: str = Field(..., pattern="^(llm|stt|tts)$")
    model_name: str
    model_version: str = "1.0"
    dataset_id: Optional[str] = None
    endpoint_url: Optional[str] = None
    streaming: bool = False
    context_lengths: List[int] = Field(default_factory=lambda: [1000])
    random_seed: int = 42


class LoadSuiteRequest(BaseModel):
    concurrency_levels: List[int] = Field(default_factory=lambda: [1, 5, 10, 25])
    requests_per_level: int = Field(default=20, ge=1, le=200)
    arrival_rate_rps: Optional[float] = None
    timeout_s: float = 10.0
    max_retries: int = 2
    streaming: bool = False
    enable_response_cache: bool = True
    prompts: List[str] = Field(default_factory=lambda: ["Summarize latency vs throughput trade-offs."])


@app.get("/health")
def health(db: Session = Depends(get_db)) -> Dict[str, Any]:
    t0 = time.perf_counter()
    db.query(JobRecord).limit(1).all()
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "status": "ok",
        "service": "ml-benchmark-platform",
        "db_check_ms": latency_ms,
        "max_concurrency_limit": settings.max_concurrency_limit,
    }


@app.post("/jobs", dependencies=[Depends(verify_api_key)])
def create_job(
    req: JobCreateRequest,
    db: Session = Depends(get_db),
    x_correlation_id: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    corr_id = x_correlation_id or str(uuid.uuid4())
    if req.idempotency_key:
        existing = db.query(JobRecord).filter(JobRecord.idempotency_key == req.idempotency_key).first()
        if existing:
            return {
                "job_id": existing.id,
                "status": existing.status,
                "idempotent_replay": True,
                "correlation_id": existing.correlation_id or corr_id,
            }

    job = JobRecord(
        job_type=req.job_type,
        idempotency_key=req.idempotency_key,
        correlation_id=corr_id,
        status="QUEUED",
        progress=0.0,
        payload_json=req.payload,
    )
    db.add(job)
    db.commit()
    db.refresh(job)

    try:
        run_demo_job.apply_async(args=[job.id, corr_id], task_id=job.id)
    except Exception as exc:
        logger.warning(f"Broker unavailable during direct API call; job persisted as QUEUED: {exc}")

    return {"job_id": job.id, "status": job.status, "idempotent_replay": False, "correlation_id": corr_id}


@app.get("/jobs/{job_id}", dependencies=[Depends(verify_api_key)])
def get_job(job_id: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    job = db.query(JobRecord).filter(JobRecord.id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return {
        "job_id": job.id,
        "job_type": job.job_type,
        "status": job.status,
        "progress": job.progress,
        "result": job.result_json,
        "error": job.error_message,
    }


@app.post("/jobs/{job_id}/cancel", dependencies=[Depends(verify_api_key)])
def cancel_job(job_id: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    job = db.query(JobRecord).filter(JobRecord.id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.status not in {"COMPLETED", "FAILED"}:
        job.status = "CANCELLED"
        db.commit()
        try:
            celery_app.control.revoke(job.id, terminate=False)
        except Exception:
            pass
    return {"job_id": job.id, "status": job.status}


@app.get("/records", dependencies=[Depends(verify_api_key)])
def list_records(limit: int = 50, language: Optional[str] = None, db: Session = Depends(get_db)) -> Dict[str, Any]:
    q = db.query(ScrapedRecord)
    if language:
        q = q.filter(ScrapedRecord.language == language)
    rows = q.limit(min(limit, 500)).all()
    return {
        "count": len(rows),
        "records": [
            {
                "id": r.id,
                "source_url": r.source_url,
                "source_type": r.source_type,
                "language": r.language,
                "dataset_version": r.dataset_version,
                "text": r.processed_content,
            }
            for r in rows
        ],
    }


@app.post("/datasets/import", dependencies=[Depends(verify_api_key)])
def import_dataset(req: DatasetImportRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    mgr = DatasetManager(db=db)
    try:
        return mgr.ingest_and_version(DatasetImportConfig(**req.model_dump()))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/datasets", dependencies=[Depends(verify_api_key)])
def list_datasets(db: Session = Depends(get_db)) -> Dict[str, Any]:
    rows = db.query(DatasetVersion).order_by(DatasetVersion.created_at.desc()).all()
    return {
        "count": len(rows),
        "datasets": [
            {
                "id": d.id,
                "name": d.name,
                "version": d.version,
                "modality": d.modality,
                "record_count": d.record_count,
                "is_synthetic": bool(d.is_synthetic),
                "lineage": d.lineage_json,
            }
            for d in rows
        ],
    }


@app.get("/datasets/{dataset_id}/preview", dependencies=[Depends(verify_api_key)])
def preview_dataset(dataset_id: str, limit: int = 10, db: Session = Depends(get_db)) -> Dict[str, Any]:
    mgr = DatasetManager(db=db)
    try:
        return mgr.preview_dataset(dataset_id=dataset_id, limit=limit)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/datasets/{dataset_id}/export", dependencies=[Depends(verify_api_key)])
def export_dataset(
    dataset_id: str,
    fmt: str = Query(default="jsonl", pattern="^(jsonl|json|csv|parquet)$"),
    db: Session = Depends(get_db),
) -> FileResponse:
    mgr = DatasetManager(db=db)
    try:
        out_path = mgr.export_dataset(dataset_id=dataset_id, fmt=fmt)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    media_types = {
        "jsonl": "application/x-ndjson",
        "json": "application/json",
        "csv": "text/csv",
        "parquet": "application/octet-stream",
    }
    return FileResponse(
        path=out_path,
        filename=os.path.basename(out_path),
        media_type=media_types.get(fmt, "application/octet-stream"),
    )


@app.post("/benchmarks/run", dependencies=[Depends(verify_api_key)])
def queue_benchmark_run(
    req: BenchmarkRunRequest,
    db: Session = Depends(get_db),
    x_correlation_id: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    corr_id = x_correlation_id or str(uuid.uuid4())
    job = JobRecord(
        job_type="benchmark",
        correlation_id=corr_id,
        status="QUEUED",
        progress=0.0,
        payload_json=req.model_dump(),
    )
    db.add(job)
    db.commit()
    db.refresh(job)
    try:
        run_demo_job.apply_async(args=[job.id, corr_id], task_id=job.id)
    except Exception as exc:
        logger.warning(f"Broker unavailable during benchmark submission; job persisted as QUEUED: {exc}")
    return {"job_id": job.id, "status": job.status, "correlation_id": corr_id}


@app.post("/failures/run-all", dependencies=[Depends(verify_api_key)])
def run_all_failures(db: Session = Depends(get_db)) -> Dict[str, Any]:
    runner = FailureScenarioRunner(db=db)
    return runner.run_all_seven_scenarios()


@app.post("/load-tests/run", dependencies=[Depends(verify_api_key)])
async def run_load_tests(req: LoadSuiteRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    load_runner = LoadBenchmarkRunner()

    def local_baseline_fn(prompt: str, streaming: bool) -> Dict[str, Any]:
        t0 = time.perf_counter()
        _ = len(prompt.split())
        model_ms = (time.perf_counter() - t0) * 1000.0 + 1.5
        return {
            "network_ms": 0.4,
            "model_inference_ms": round(model_ms, 3),
            "estimated_cost_usd": 0.0,
        }

    cfg = LoadTestConfig(
        concurrency_levels=req.concurrency_levels,
        requests_per_level=req.requests_per_level,
        arrival_rate_rps=req.arrival_rate_rps,
        timeout_s=req.timeout_s,
        max_retries=req.max_retries,
        streaming=req.streaming,
        enable_response_cache=req.enable_response_cache,
    )
    report = await load_runner.run_load_suite(config=cfg, prompts=req.prompts, invoke_fn=local_baseline_fn)
    run_rec = BenchmarkRun(
        name="load_test_suite",
        modality="load",
        model_name="local_baseline_probe",
        status="COMPLETED",
        config_json=req.model_dump(),
        metrics_json=report,
    )
    db.add(run_rec)
    db.commit()
    db.refresh(run_rec)
    return {"run_id": run_rec.id, "report": report}


@app.get("/benchmarks", dependencies=[Depends(verify_api_key)])
def list_benchmarks(db: Session = Depends(get_db)) -> Dict[str, Any]:
    runs = db.query(BenchmarkRun).order_by(BenchmarkRun.created_at.desc()).all()
    return {
        "count": len(runs),
        "runs": [
            {
                "id": r.id,
                "name": r.name,
                "modality": r.modality,
                "model_name": r.model_name,
                "status": r.status,
                "metrics": r.metrics_json,
            }
            for r in runs
        ],
    }
