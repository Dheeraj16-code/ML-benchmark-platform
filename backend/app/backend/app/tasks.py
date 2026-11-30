import asyncio
from app.acquisition.engine import DistributedAcquisitionEngine, SourceTarget
from app.celery_app import celery_app
from app.config import settings
from app.db import SessionLocal
from app.logging_utils import get_logger
from app.models import JobRecord

logger = get_logger("worker.tasks", settings.log_level)


@celery_app.task(
    bind=True,
    name="app.tasks.run_demo_job",
    autoretry_for=(TimeoutError, ConnectionError),
    retry_backoff=True,
    retry_jitter=True,
    retry_kwargs={"max_retries": 3},
)
def run_demo_job(self, job_id: str, correlation_id: str) -> dict:
    db = SessionLocal()
    try:
        job = db.query(JobRecord).filter(JobRecord.id == job_id).first()
        if not job:
            logger.warning("Job not found in database", extra={"job_id": job_id, "correlation_id": correlation_id})
            return {"status": "missing", "job_id": job_id}

        if job.status == "CANCELLED":
            logger.info("Job cancelled before execution", extra={"job_id": job_id, "correlation_id": correlation_id})
            return {"status": "CANCELLED", "job_id": job_id}

        job.status = "RUNNING"
        job.progress = 20.0
        db.commit()

        payload = job.payload_json or {}
        if job.job_type == "scrape" and isinstance(payload.get("targets"), list):
            targets = [
                SourceTarget(
                    url=t["url"],
                    source_type=t.get("source_type", "static_html"),
                    language=t.get("language", "en"),
                    license_info=t.get("license_info", "public_domain_or_permissive"),
                    css_selector=t.get("css_selector", "p"),
                    max_pages=int(t.get("max_pages", 2)),
                )
                for t in payload["targets"]
            ]
            engine = DistributedAcquisitionEngine(db=db)
            summary = asyncio.run(
                engine.run_batch(
                    targets=targets,
                    dataset_version=payload.get("dataset_version", "v1"),
                    dataset_name=payload.get("dataset_name", "scraped_corpus"),
                )
            )
            job.result_json = summary
        else:
            job.result_json = {"message": "Core worker pipeline verified", "input": payload}

        job.status = "COMPLETED"
        job.progress = 100.0
        db.commit()
        return {"status": "COMPLETED", "job_id": job_id}
    except Exception as exc:
        db.rollback()
        job = db.query(JobRecord).filter(JobRecord.id == job_id).first()
        if job and self.request.retries >= self.max_retries:
            job.status = "FAILED"
            job.error_message = str(exc)
            db.commit()
        logger.error("Job failed", extra={"job_id": job_id, "correlation_id": correlation_id})
        raise
    finally:
        db.close()
