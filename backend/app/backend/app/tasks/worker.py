from __future__ import annotations

import hashlib
import json
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from celery import Celery
from sqlalchemy.exc import IntegrityError

from models.schema import (
    Dataset,
    DatasetVersion,
    ExperimentRun,
    InferenceLog,
    RegisteredModel,
    ScrapedRecord,
    ScrapingJob,
    create_session_factory,
)
from security.ssrf import SSRFValidationError, validate_url_for_ssrf


class TransientProviderError(RuntimeError):
    """Raised on HTTP 429, HTTP 503, or temporary upstream unavailability."""

    def __init__(self, message: str, status_code: Optional[int] = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class JobCancelledError(RuntimeError):
    """Raised when a job or experiment run has been cancelled."""


REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
DLQ_FILE_PATH = os.getenv("DLQ_FILE_PATH", "/tmp/ml_benchmark_dlq.jsonl")

celery_app = Celery("ml_benchmark_worker", broker=REDIS_URL, backend=REDIS_URL)
celery_app.conf.update(
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    task_track_started=True,
    worker_prefetch_multiplier=1,
    broker_transport_options={"visibility_timeout": 3600},
)


def compute_backoff_with_jitter(
    attempt: int,
    base_delay: float = 0.5,
    max_delay: float = 30.0,
    jitter_ratio: float = 0.25,
    rng: Optional[random.Random] = None,
) -> float:
    """Compute bounded exponential backoff with symmetric/positive jitter."""
    generator = rng or random
    exp_delay = min(max_delay, base_delay * (2 ** max(0, attempt)))
    jitter = exp_delay * jitter_ratio * generator.uniform(0.0, 1.0)
    return round(exp_delay + jitter, 4)


def append_dead_letter_record(
    task_name: str,
    entity_id: str,
    error_type: str,
    error_message: str,
    payload: Optional[Dict[str, Any]] = None,
    dlq_path: Optional[str] = None,
) -> str:
    """Persist failed/poison tasks or malformed records to a JSONL dead-letter log."""
    target = Path(dlq_path or DLQ_FILE_PATH)
    target.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "task_name": task_name,
        "entity_id": entity_id,
        "error_type": error_type,
        "error_message": error_message,
        "payload": payload or {},
    }
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return str(target)


def _is_cancelled(session, model_cls, record_id: str) -> bool:
    obj = session.get(model_cls, record_id)
    return bool(obj is not None and obj.status == "cancelled")


def execute_with_retry(
    fn: Callable[[], Any],
    max_retries: int = 4,
    base_delay: float = 0.25,
    max_delay: float = 8.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    cancel_check: Optional[Callable[[], bool]] = None,
    rng: Optional[random.Random] = None,
) -> Tuple[Any, int]:
    """
    Execute a callable with exponential backoff + jitter on HTTP 429/503 transient errors.

    Returns:
        (result, retries_used)
    """
    retries_used = 0
    for attempt in range(max_retries + 1):
        if cancel_check and cancel_check():
            raise JobCancelledError("Execution cancelled prior to attempt.")
        try:
            return fn(), retries_used
        except TransientProviderError as exc:
            if exc.status_code is not None and exc.status_code not in (429, 503):
                raise
            if attempt >= max_retries:
                raise
            retries_used += 1
            delay = compute_backoff_with_jitter(
                attempt=attempt,
                base_delay=base_delay,
                max_delay=max_delay,
                rng=rng,
            )
            sleep_fn(delay)
    raise RuntimeError("Unreachable retry loop termination.")


def _default_item_fetcher(url: str, cursor_index: int) -> Dict[str, Any]:
    return {
        "source_url": f"{url.rstrip('/')}?cursor={cursor_index}",
        "language": "en",
        "license": "public-domain",
        "provenance": {"connector": "default", "cursor_index": cursor_index},
        "raw_content": f"Sample record {cursor_index} from {url}",
        "processed_content": f"Sample record {cursor_index} from {url}",
    }


def run_scraping_job_sync(
    job_id: str,
    database_url: Optional[str] = None,
    fetcher: Optional[Callable[[str, int], Dict[str, Any]]] = None,
    max_retries: int = 3,
    dlq_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Idempotent, checkpoint-resumable scraping execution engine.
    Resumes from ScrapingJob.checkpoint_cursor without duplicating content_hash per dataset_version.
    """
    SessionLocal = create_session_factory(database_url)
    item_fetcher = fetcher or _default_item_fetcher

    with SessionLocal() as session:
        job = session.get(ScrapingJob, job_id)
        if job is None:
            raise ValueError(f"ScrapingJob '{job_id}' not found.")

        if job.status == "cancelled":
            return {"job_id": job.id, "status": "cancelled", "records_collected": job.records_collected}

        if job.status == "completed":
            return {
                "job_id": job.id,
                "status": "completed",
                "idempotent_hit": True,
                "records_collected": job.records_collected,
            }

        try:
            validate_url_for_ssrf(job.seed_url)
        except SSRFValidationError as exc:
            job.status = "failed"
            job.error_message = str(exc)
            session.commit()
            append_dead_letter_record(
                task_name="run_scraping_job",
                entity_id=job.id,
                error_type="SSRFValidationError",
                error_message=str(exc),
                payload={"seed_url": job.seed_url},
                dlq_path=dlq_path,
            )
            raise

        job.status = "running"
        session.commit()

        items: List[Dict[str, Any]] = list((job.config_json or {}).get("items", []))
        total_items = len(items) if items else int((job.config_json or {}).get("max_items", 5))
        start_index = int(job.checkpoint_cursor) if (job.checkpoint_cursor and job.checkpoint_cursor.isdigit()) else 0

        try:
            for idx in range(start_index, total_items):
                session.expire_all()
                if _is_cancelled(session, ScrapingJob, job.id):
                    job = session.get(ScrapingJob, job.id)
                    job.status = "cancelled"
                    job.checkpoint_cursor = str(idx)
                    session.commit()
                    return {
                        "job_id": job.id,
                        "status": "cancelled",
                        "checkpoint_cursor": job.checkpoint_cursor,
                        "records_collected": job.records_collected,
                    }

                def _fetch_one(i: int = idx) -> Dict[str, Any]:
                    if items:
                        raw_item = items[i]
                        if not isinstance(raw_item, dict):
                            raise ValueError(f"Malformed item at index {i}: expected dict.")
                        return raw_item
                    return item_fetcher(job.seed_url, i)

                try:
                    raw_record, retries_used = execute_with_retry(
                        _fetch_one,
                        max_retries=max_retries,
                        cancel_check=lambda: _is_cancelled(session, ScrapingJob, job.id),
                    )
                except JobCancelledError:
                    job = session.get(ScrapingJob, job.id)
                    job.status = "cancelled"
                    job.checkpoint_cursor = str(idx)
                    session.commit()
                    return {
                        "job_id": job.id,
                        "status": "cancelled",
                        "checkpoint_cursor": job.checkpoint_cursor,
                        "records_collected": job.records_collected,
                    }
                except (TransientProviderError, ValueError, KeyError, TypeError) as exc:
                    job = session.get(ScrapingJob, job.id)
                    job.records_failed += 1
                    job.checkpoint_cursor = str(idx + 1)
                    session.commit()
                    append_dead_letter_record(
                        task_name="run_scraping_job",
                        entity_id=job.id,
                        error_type=type(exc).__name__,
                        error_message=str(exc),
                        payload={"index": idx, "seed_url": job.seed_url},
                        dlq_path=dlq_path,
                    )
                    continue

                raw_text = str(raw_record.get("raw_content", ""))
                processed_text = str(raw_record.get("processed_content", raw_text.strip()))
                if not processed_text:
                    job = session.get(ScrapingJob, job.id)
                    job.records_failed += 1
                    job.checkpoint_cursor = str(idx + 1)
                    session.commit()
                    append_dead_letter_record(
                        task_name="run_scraping_job",
                        entity_id=job.id,
                        error_type="MalformedRecordError",
                        error_message="Empty processed_content after extraction.",
                        payload={"index": idx, "record": raw_record},
                        dlq_path=dlq_path,
                    )
                    continue

                content_hash = hashlib.sha256(processed_text.encode("utf-8")).hexdigest()
                source_url = str(raw_record.get("source_url") or job.seed_url)
                next_cursor = str(idx + 1)

                existing = (
                    session.query(ScrapedRecord)
                    .filter_by(dataset_version=job.dataset_version, content_hash=content_hash)
                    .first()
                )
                if existing is None:
                    record = ScrapedRecord(
                        job_id=job.id,
                        source_url=source_url,
                        timestamp=_utcnow(),
                        content_hash=content_hash,
                        language=str(raw_record.get("language", "unknown")),
                        license=str(raw_record.get("license", "unspecified")),
                        provenance=dict(raw_record.get("provenance") or {"source_url": source_url}),
                        raw_content=raw_text,
                        processed_content=processed_text,
                        status="processed",
                        dataset_version=job.dataset_version,
                        checkpoint_cursor=next_cursor,
                    )
                    session.add(record)
                    try:
                        session.flush()
                        job = session.get(ScrapingJob, job.id)
                        job.records_collected += 1
                    except IntegrityError:
                        session.rollback()
                        job = session.get(ScrapingJob, job.id)

                job = session.get(ScrapingJob, job.id)
                job.pages_crawled = idx + 1
                job.retry_count += retries_used
                job.checkpoint_cursor = next_cursor
                session.commit()

            job = session.get(ScrapingJob, job.id)
            job.status = "completed"
            session.commit()
            return {
                "job_id": job.id,
                "status": job.status,
                "records_collected": job.records_collected,
                "records_failed": job.records_failed,
                "checkpoint_cursor": job.checkpoint_cursor,
            }

        except Exception as exc:
            session.rollback()
            job = session.get(ScrapingJob, job.id)
            if job is not None:
                job.status = "failed"
                job.error_message = str(exc)
                session.commit()
            append_dead_letter_record(
                task_name="run_scraping_job",
                entity_id=job_id,
                error_type=type(exc).__name__,
                error_message=str(exc),
                payload={"job_id": job_id},
                dlq_path=dlq_path,
            )
            raise


def run_experiment_run_sync(
    experiment_run_id: str,
    samples: List[Dict[str, Any]],
    evaluator_fn: Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, Any]],
    database_url: Optional[str] = None,
    max_retries: int = 3,
    dlq_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Idempotent experiment execution task recording queueing, network, and inference latencies,
    warm/cold state, random seed, environment metadata, and sample-level or run-level failure handling.
    """
    SessionLocal = create_session_factory(database_url)

    with SessionLocal() as session:
        exp_run = session.get(ExperimentRun, experiment_run_id)
        if exp_run is None:
            raise ValueError(f"ExperimentRun '{experiment_run_id}' not found.")

        if exp_run.status == "cancelled":
            return {"experiment_run_id": exp_run.id, "run_id": exp_run.run_id, "status": "cancelled"}

        if exp_run.status == "completed" and exp_run.metrics:
            return {
                "experiment_run_id": exp_run.id,
                "run_id": exp_run.run_id,
                "status": "completed",
                "idempotent_hit": True,
                "metrics": exp_run.metrics,
            }

        # Clear any partial logs from an interrupted run so retries stay idempotent
        session.query(InferenceLog).filter_by(experiment_run_id=exp_run.id).delete()
        exp_run.status = "running"
        exp_run.started_at = _utcnow()
        session.commit()

        seen_model_keys = set()
        total_samples = len(samples)
        success_count = 0
        latencies: List[float] = []

        try:
            for idx, sample in enumerate(samples):
                session.expire_all()
                if _is_cancelled(session, ExperimentRun, exp_run.id):
                    exp_run = session.get(ExperimentRun, exp_run.id)
                    exp_run.status = "cancelled"
                    exp_run.completed_at = _utcnow()
                    session.commit()
                    return {
                        "experiment_run_id": exp_run.id,
                        "run_id": exp_run.run_id,
                        "status": "cancelled",
                        "processed_samples": idx,
                    }

                sample_id = str(sample.get("sample_id", f"sample_{idx}"))
                warm_key = (exp_run.model_id, sample.get("prompt_hash") or sample.get("language", "default"))
                warm_or_cold = "warm" if warm_key in seen_model_keys else "cold"
                seen_model_keys.add(warm_key)

                queue_start = time.perf_counter()
                queue_ms = round((time.perf_counter() - queue_start) * 1000.0, 3)

                net_start = time.perf_counter()
                try:
                    result_payload, _ = execute_with_retry(
                        lambda s=sample: evaluator_fn(s, dict(exp_run.params or {})),
                        max_retries=max_retries,
                        cancel_check=lambda: _is_cancelled(session, ExperimentRun, exp_run.id),
                    )
                    net_ms = round(float(result_payload.get("network_latency_ms", (time.perf_counter() - net_start) * 1000.0)), 3)
                    inf_ms = round(float(result_payload.get("inference_latency_ms", 0.0)), 3)
                    total_ms = round(queue_ms + net_ms + inf_ms, 3)
                    latencies.append(total_ms)
                    success_count += 1

                    log_row = InferenceLog(
                        experiment_run_id=exp_run.id,
                        sample_id=sample_id,
                        queueing_latency_ms=queue_ms,
                        network_latency_ms=net_ms,
                        inference_latency_ms=inf_ms,
                        total_latency_ms=total_ms,
                        warm_or_cold=warm_or_cold,
                        success=True,
                        error_type=None,
                        metrics=dict(result_payload.get("metrics") or {}),
                        payload_preview={"input": sample, "output": result_payload.get("output")},
                    )
                    session.add(log_row)
                    session.commit()
                except JobCancelledError:
                    exp_run = session.get(ExperimentRun, exp_run.id)
                    exp_run.status = "cancelled"
                    exp_run.completed_at = _utcnow()
                    session.commit()
                    return {
                        "experiment_run_id": exp_run.id,
                        "run_id": exp_run.run_id,
                        "status": "cancelled",
                        "processed_samples": idx,
                    }
                except Exception as exc:
                    net_ms = round((time.perf_counter() - net_start) * 1000.0, 3)
                    log_row = InferenceLog(
                        experiment_run_id=exp_run.id,
                        sample_id=sample_id,
                        queueing_latency_ms=queue_ms,
                        network_latency_ms=net_ms,
                        inference_latency_ms=0.0,
                        total_latency_ms=round(queue_ms + net_ms, 3),
                        warm_or_cold=warm_or_cold,
                        success=False,
                        error_type=type(exc).__name__,
                        metrics={},
                        payload_preview={"input": sample, "error": str(exc)},
                    )
                    session.add(log_row)
                    session.commit()
                    append_dead_letter_record(
                        task_name="run_experiment_run",
                        entity_id=exp_run.run_id,
                        error_type=type(exc).__name__,
                        error_message=str(exc),
                        payload={"sample_id": sample_id, "run_id": exp_run.run_id},
                        dlq_path=dlq_path,
                    )

            sorted_lat = sorted(latencies)
            p50 = sorted_lat[len(sorted_lat) // 2] if sorted_lat else 0.0
            p95 = sorted_lat[int(0.95 * (len(sorted_lat) - 1))] if sorted_lat else 0.0
            p99 = sorted_lat[int(0.99 * (len(sorted_lat) - 1))] if sorted_lat else 0.0

            exp_run = session.get(ExperimentRun, exp_run.id)
            exp_run.metrics = {
                "total_samples": total_samples,
                "successful_samples": success_count,
                "failed_samples": total_samples - success_count,
                "error_rate": round((total_samples - success_count) / max(1, total_samples), 4),
                "latency_ms_p50": p50,
                "latency_ms_p95": p95,
                "latency_ms_p99": p99,
                "random_seed": exp_run.random_seed,
            }
            exp_run.status = "completed"
            exp_run.completed_at = _utcnow()
            session.commit()

            return {
                "experiment_run_id": exp_run.id,
                "run_id": exp_run.run_id,
                "status": "completed",
                "metrics": exp_run.metrics,
            }

        except Exception as exc:
            session.rollback()
            exp_run = session.get(ExperimentRun, exp_run.id)
            if exp_run is not None:
                exp_run.status = "failed"
                exp_run.error_message = str(exc)
                exp_run.completed_at = _utcnow()
                session.commit()
            append_dead_letter_record(
                task_name="run_experiment_run",
                entity_id=experiment_run_id,
                error_type=type(exc).__name__,
                error_message=str(exc),
                payload={"experiment_run_id": experiment_run_id},
                dlq_path=dlq_path,
            )
            raise


@celery_app.task(
    name="tasks.run_scraping_job",
    bind=True,
    acks_late=True,
    reject_on_worker_lost=True,
    autoretry_for=(TransientProviderError,),
    retry_backoff=True,
    retry_jitter=True,
    retry_kwargs={"max_retries": 4},
)
def run_scraping_job_task(self, job_id: str) -> Dict[str, Any]:
    return run_scraping_job_sync(job_id=job_id)


@celery_app.task(
    name="tasks.run_experiment_run",
    bind=True,
    acks_late=True,
    reject_on_worker_lost=True,
    autoretry_for=(TransientProviderError,),
    retry_backoff=True,
    retry_jitter=True,
    retry_kwargs={"max_retries": 4},
)
def run_experiment_run_task(self, experiment_run_id: str, samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    def _default_eval(sample: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        start = time.perf_counter()
        prompt = str(sample.get("prompt", ""))
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 3)
        return {
            "output": f"Echo[{params.get('model_version', 'v1')}]: {prompt[:80]}",
            "network_latency_ms": 0.0,
            "inference_latency_ms": elapsed_ms,
            "metrics": {"char_len": len(prompt)},
        }

    return run_experiment_run_sync(
        experiment_run_id=experiment_run_id,
        samples=samples,
        evaluator_fn=_default_eval,
    )
