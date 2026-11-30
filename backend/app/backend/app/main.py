# backend/app/main.py
import uuid
from typing import Any
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.config import settings
from app.db import Base, engine, get_db
from app.logging_utils import get_logger
from app.models import JobRecord
from app.tasks import run_demo_job

Base.metadata.create_all(bind=engine)

logger = get_logger("backend.api", settings.log_level)

app = FastAPI(
    title="ML Research & Benchmarking Platform API",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class JobCreateRequest(BaseModel):
    job_type: str = Field(default="benchmark", min_length=2, max_length=64)
    idempotency_key: str | None = Field(default=None, max_length=128)
    payload: dict[str, Any] = Field(default_factory=dict)


def verify_api_key(x_api_key: str | None = Header(default=None)) -> None:
    if settings.app_env == "production" and x_api_key != settings.api_key:
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")


@app.middleware("http")
async def add_correlation_id(request, call_next):
    corr_id = request.headers.get("X-Correlation-ID") or str(uuid.uuid4())
    response = await call_next(request)
    response.headers["X-Correlation-ID"] = corr_id
    return response


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok", "service": "ml-benchmark-platform"}


@app.post("/api/jobs", dependencies=[Depends(verify_api_key)])
def create_job(req: JobCreateRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    corr_id = str(uuid.uuid4())

    # Idempotency check so duplicate submissions don't spawn duplicate jobs
    if req.idempotency_key:
        existing = db.query(JobRecord).filter(JobRecord.idempotency_key == req.idempotency_key).first()
        if existing:
            return {
                "job_id": existing.id,
                "status": existing.status,
                "deduplicated": True,
            }

    job = JobRecord(
        idempotency_key=req.idempotency_key,
        job_type=req.job_type,
        status="QUEUED",
        progress=0.0,
        payload_json=req.payload,
    )
    db.add(job)
    db.commit()
    db.refresh(job)

    run_demo_job.delay(job.id, corr_id)
    logger.info("Enqueued job", extra={"job_id": job.id, "correlation_id": corr_id})
    return {"job_id": job.id, "status": job.status, "deduplicated": False}


@app.get("/api/jobs/{job_id}", dependencies=[Depends(verify_api_key)])
def get_job(job_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    job = db.query(JobRecord).filter(JobRecord.id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return {
        "job_id": job.id,
        "job_type": job.job_type,
        "status": job.status,
        "progress": job.progress,
        "result": job.result_json,
        "error": job.error_message,
    }


@app.post("/api/jobs/{job_id}/cancel", dependencies=[Depends(verify_api_key)])
def cancel_job(job_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    job = db.query(JobRecord).filter(JobRecord.id == job_id).first()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    if job.status in {"QUEUED", "RUNNING"}:
        job.status = "CANCELLED"
        db.commit()
    return {"job_id": job.id, "status": job.status}
