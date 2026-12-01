from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

import pytest
from jiwer import cer, wer

from models.schema import (
    Dataset,
    DatasetVersion,
    Experiment,
    ExperimentRun,
    RegisteredModel,
    ScrapedRecord,
    ScrapingJob,
    create_session_factory,
)
from security.ssrf import SSRFPolicy, SSRFValidationError, is_safe_url, validate_url_for_ssrf
from tasks.worker import (
    TransientProviderError,
    execute_with_retry,
    run_experiment_run_sync,
    run_scraping_job_sync,
)


def test_ssrf_blocks_localhost_private_and_metadata_ips():
    policy = SSRFPolicy(allow_dns_resolution=False)

    unsafe_urls = [
        "http://localhost:8000/admin",
        "http://127.0.0.1/health",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.5/internal",
        "http://172.16.0.10/db",
        "http://192.168.1.1/router",
        "http://[::1]:8080/test",
        "file:///etc/passwd",
        "ftp://example.com/file.txt",
        "http://user:pass@example.com/resource",
    ]

    for bad_url in unsafe_urls:
        assert is_safe_url(bad_url, policy=policy) is False
        with pytest.raises(SSRFValidationError):
            validate_url_for_ssrf(bad_url, policy=policy)


def test_ssrf_allows_public_http_and_https_with_mocked_dns(monkeypatch):
    policy = SSRFPolicy(allow_dns_resolution=True)
    monkeypatch.setattr(
        "security.ssrf._resolve_host_ips",
        lambda hostname, port, timeout: ["93.184.216.34"],
    )

    normalized, ips = validate_url_for_ssrf("https://example.org/datasets", policy=policy)
    assert normalized == "https://example.org/datasets"
    assert ips == ["93.184.216.34"]


def test_wer_and_cer_math_accuracy():
    reference = "hello world speech benchmark"
    hypothesis = "hello word speech benchmark"

    computed_wer = wer(reference, hypothesis)
    computed_cer = cer(reference, hypothesis)

    # 1 substitution out of 3 reference words => 1/3 WER
    assert pytest.approx(computed_wer, rel=1e-6) == 1.0 / 3.0
    assert 0.0 < computed_cer < computed_wer


def test_deduplication_hashing_and_checkpoint_crash_recovery(tmp_path: Path):
    db_url = f"sqlite:///{tmp_path / 'platform.db'}"
    dlq_file = str(tmp_path / "dlq.jsonl")
    SessionLocal = create_session_factory(db_url)

    shared_text = "Reproducible evaluation across LLM STT and TTS pipelines."
    shared_hash = hashlib.sha256(shared_text.encode("utf-8")).hexdigest()

    items: List[Dict[str, Any]] = [
        {
            "source_url": "https://public.example.org/doc-1",
            "language": "en",
            "license": "CC-BY-4.0",
            "provenance": {"source": "doc-1"},
            "raw_content": shared_text,
            "processed_content": shared_text,
        },
        {
            "source_url": "https://public.example.org/doc-1-dup",
            "language": "en",
            "license": "CC-BY-4.0",
            "provenance": {"source": "doc-1-dup"},
            "raw_content": shared_text,
            "processed_content": shared_text,  # Exact content_hash duplicate
        },
        {
            "source_url": "https://public.example.org/doc-2",
            "language": "hi",
            "license": "CC-BY-4.0",
            "provenance": {"source": "doc-2"},
            "raw_content": "यह एक परीक्षण रिकॉर्ड है।",
            "processed_content": "यह एक परीक्षण रिकॉर्ड है।",
        },
        {
            "source_url": "https://public.example.org/bad-record",
            "language": "en",
            "license": "CC-BY-4.0",
            "provenance": {"source": "bad-record"},
            "raw_content": "",
            "processed_content": "",  # Malformed record -> DLQ, no crash
        },
    ]

    with SessionLocal() as session:
        job = ScrapingJob(
            id="job-crash-test",
            idempotency_key="idem-job-1",
            source_type="static_html",
            seed_url="https://public.example.org",
            dataset_version="v1.0.0",
            status="running",
            checkpoint_cursor="1",  # Simulate worker crash right after item 0
            pages_crawled=1,
            records_collected=1,
            config_json={"items": items},
        )
        session.add(job)
        session.add(
            ScrapedRecord(
                job_id=job.id,
                source_url=items[0]["source_url"],
                content_hash=shared_hash,
                language="en",
                license="CC-BY-4.0",
                provenance={"source": "doc-1"},
                raw_content=shared_text,
                processed_content=shared_text,
                status="processed",
                dataset_version="v1.0.0",
                checkpoint_cursor="1",
            )
        )
        session.commit()

    result = run_scraping_job_sync(
        job_id="job-crash-test",
        database_url=db_url,
        dlq_path=dlq_file,
    )

    assert result["status"] == "completed"
    # Item 0 was already saved; item 1 is duplicate; item 2 is new; item 3 goes to DLQ => 2 unique records
    assert result["records_collected"] == 2
    assert result["records_failed"] == 1

    with SessionLocal() as session:
        records = session.query(ScrapedRecord).filter_by(dataset_version="v1.0.0").all()
        hashes = [r.content_hash for r in records]
        assert len(records) == 2
        assert len(set(hashes)) == 2

    dlq_lines = Path(dlq_file).read_text(encoding="utf-8").strip().splitlines()
    assert len(dlq_lines) == 1
    assert json.loads(dlq_lines[0])["error_type"] == "MalformedRecordError"


def test_transient_429_503_retry_and_idempotent_experiment_run(tmp_path: Path):
    db_url = f"sqlite:///{tmp_path / 'exp.db'}"
    SessionLocal = create_session_factory(db_url)

    attempts = {"count": 0}

    def _flaky_call():
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise TransientProviderError("Rate limited", status_code=429)
        if attempts["count"] == 2:
            raise TransientProviderError("Service unavailable", status_code=503)
        return "ok"

    val, retries = execute_with_retry(
        _flaky_call,
        max_retries=3,
        base_delay=0.01,
        max_delay=0.05,
        sleep_fn=lambda _: None,
    )
    assert val == "ok"
    assert retries == 2

    with SessionLocal() as session:
        ds = Dataset(id="ds-1", name="eval_set", modality="llm")
        dsv = DatasetVersion(
            id="dsv-1",
            dataset_id=ds.id,
            version_tag="v1",
            storage_uri="s3://bucket/eval_v1.jsonl",
            manifest_hash="abc123",
            record_count=2,
            is_synthetic=False,
        )
        mdl = RegisteredModel(
            id="mdl-1",
            name="llama-3.2-1b",
            modality="llm",
            provider="ollama",
            model_version="1b",
            adapter_class="OllamaLLMAdapter",
            endpoint_url="http://ollama:11434",
            api_key_env_var=None,
        )
        exp = Experiment(id="exp-1", name="context_check", modality="llm")
        exp_run = ExperimentRun(
            id="run-pk-1",
            run_id="run-unique-001",
            experiment_id=exp.id,
            dataset_version_id=dsv.id,
            model_id=mdl.id,
            status="queued",
            params={"temperature": 0.0},
            random_seed=42,
            environment_metadata={"python": "3.11"},
        )
        session.add_all([ds, dsv, mdl, exp, exp_run])
        session.commit()

    samples = [
        {"sample_id": "s1", "prompt": "What is 2+2?", "language": "en"},
        {"sample_id": "s2", "prompt": "Explain latency.", "language": "en"},
    ]

    def _eval_fn(sample: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "output": f"ans:{sample['sample_id']}",
            "network_latency_ms": 12.5,
            "inference_latency_ms": 45.0,
            "metrics": {"exact_match": 1.0},
        }

    first_run = run_experiment_run_sync(
        experiment_run_id="run-pk-1",
        samples=samples,
        evaluator_fn=_eval_fn,
        database_url=db_url,
    )
    assert first_run["status"] == "completed"
    assert first_run["metrics"]["successful_samples"] == 2

    # Second call with same completed ExperimentRun is idempotent
    second_run = run_experiment_run_sync(
        experiment_run_id="run-pk-1",
        samples=samples,
        evaluator_fn=_eval_fn,
        database_url=db_url,
    )
    assert second_run.get("idempotent_hit") is True
    assert second_run["metrics"]["successful_samples"] == 2

   PYTHONPATH=backend pytest -v tests/test_core.py
