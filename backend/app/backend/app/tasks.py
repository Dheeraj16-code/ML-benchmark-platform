import asyncio
import json
from typing import Any, Dict, List

from app.acquisition.engine import DistributedAcquisitionEngine, SourceTarget
from app.benchmarking.adapters import (
    LocalTransformersLLMAdapter,
    OpenAICompatibleLLMAdapter,
    ToneCadenceTTSAdapter,
    WaveEnergyFallbackSTTAdapter,
)
from app.benchmarking.runner import BenchmarkRunner
from app.celery_app import celery_app
from app.config import settings
from app.datasets.manager import DatasetImportConfig, DatasetManager
from app.db import SessionLocal
from app.execution.reliability_and_load import build_reproducibility_bundle
from app.logging_utils import get_logger
from app.models import BenchmarkRun, DatasetVersion, JobRecord

logger = get_logger("worker.tasks", settings.log_level)


def _load_dataset_samples(db, dataset_id: str | None) -> tuple[List[Dict[str, Any]], DatasetVersion | None]:
    if not dataset_id:
        return [], None
    dv = db.query(DatasetVersion).filter(DatasetVersion.id == dataset_id).first()
    if not dv or not dv.file_path:
        return [], dv
    samples: List[Dict[str, Any]] = []
    try:
        with open(dv.file_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    samples.append(json.loads(line))
    except Exception:
        return [], dv
    return samples, dv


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

        payload: Dict[str, Any] = job.payload_json or {}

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

        elif job.job_type == "dataset_import":
            mgr = DatasetManager(db=db)
            cfg = DatasetImportConfig(
                name=payload.get("name", "imported_dataset"),
                version=payload.get("version", "v1"),
                modality=payload.get("modality", "llm"),
                source_type=payload.get("source_type", "local_file"),
                source_location=payload.get("source_location", "sample_data/multilingual_eval_sample.jsonl"),
                required_fields=payload.get("required_fields"),
                allowed_languages=payload.get("allowed_languages"),
                transformations=payload.get("transformations"),
                is_synthetic=bool(payload.get("is_synthetic", False)),
                sample_size=payload.get("sample_size"),
                random_seed=int(payload.get("random_seed", 42)),
                hf_split=payload.get("hf_split", "train"),
                parent_dataset_id=payload.get("parent_dataset_id"),
            )
            job.result_json = mgr.ingest_and_version(cfg)

        elif job.job_type == "benchmark":
            modality = str(payload.get("modality", "tts")).lower()
            model_name = str(payload.get("model_name", "tone_cadence_v1"))
            dataset_id = payload.get("dataset_id")
            samples, dv = _load_dataset_samples(db, dataset_id)
            runner = BenchmarkRunner()
            mgr = DatasetManager(db=db)

            if modality == "llm":
                endpoint = payload.get("endpoint_url")
                adapter = (
                    OpenAICompatibleLLMAdapter(
                        model_name=model_name, endpoint_url=endpoint, api_key=payload.get("api_key")
                    )
                    if endpoint
                    else LocalTransformersLLMAdapter(model_name=model_name)
                )
                metrics = runner.run_llm_benchmark(
                    adapter=adapter,
                    samples=samples,
                    context_lengths=payload.get("context_lengths") or [1000],
                    use_streaming=bool(payload.get("streaming", False)),
                )
            elif modality == "stt":
                stt_adapter = WaveEnergyFallbackSTTAdapter(model_name=model_name)
                metrics = runner.run_stt_benchmark(
                    adapter=stt_adapter,
                    samples=samples,
                    simulate_streaming=bool(payload.get("streaming", True)),
                )
            else:
                tts_adapter = ToneCadenceTTSAdapter(model_name=model_name)
                stt_eval = WaveEnergyFallbackSTTAdapter(model_name="independent_stt_eval")
                metrics = runner.run_tts_benchmark(
                    tts_adapter=tts_adapter,
                    prompts=samples,
                    independent_stt_evaluator=stt_eval,
                )

            sample_ids = [str(s.get("id") or s.get("sample_id") or i) for i, s in enumerate(samples)]
            repro = build_reproducibility_bundle(
                experiment_id=job.id,
                dataset_name=dv.name if dv else "inline_or_default",
                dataset_version=dv.version if dv else "v0",
                sample_ids=sample_ids,
                model_id=model_name,
                model_version=str(payload.get("model_version", "1.0")),
                model_params=payload.get("model_params") or {},
                prompt_config=payload.get("prompt_config") or {},
                runtime_config={"streaming": bool(payload.get("streaming", False))},
                seed=int(payload.get("random_seed", 42)),
            )

            run_rec = BenchmarkRun(
                name=str(payload.get("run_name") or f"{modality}_{model_name}"),
                modality=modality,
                model_name=model_name,
                dataset_id=dv.id if dv else None,
                status="COMPLETED",
                config_json={**payload, "reproducibility": repro},
                metrics_json=metrics,
            )
            db.add(run_rec)
            db.commit()
            db.refresh(run_rec)
            if dv:
                mgr.link_benchmark_lineage(dv.id, run_rec.id)

            job.result_json = {"benchmark_run_id": run_rec.id, "reproducibility_hash": repro["reproducibility_hash"], "metrics": metrics}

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
