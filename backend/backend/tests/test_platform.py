import asyncio
import json
import os
import tempfile

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.benchmarking.adapters import ToneCadenceTTSAdapter, WaveEnergyFallbackSTTAdapter
from app.benchmarking.runner import BenchmarkRunner, compute_wer_cer, percentile
from app.config import validate_safe_url
from app.datasets.manager import DatasetImportConfig, DatasetManager
from app.db import Base, get_db
from app.execution.reliability_and_load import (
    FailureIsolationStore,
    FailureScenarioRunner,
    LoadBenchmarkRunner,
    LoadTestConfig,
    build_reproducibility_bundle,
)
from app.main import app


def _make_test_db(tmp_dir: str):
    db_path = os.path.join(tmp_dir, "test_platform.db")
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False})
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)
    return TestingSessionLocal


def test_ssrf_and_metrics_math():
    assert validate_safe_url("https://example.org/data") == "https://example.org/data"
    try:
        validate_safe_url("http://127.0.0.1:8080/admin")
        assert False, "Expected loopback URL to be blocked"
    except ValueError:
        pass

    scores = compute_wer_cer("hello world", "hello world")
    assert scores["wer"] == 0.0
    assert scores["cer"] == 0.0
    assert percentile([10.0, 20.0, 30.0, 40.0, 50.0], 50) == 30.0


def test_dataset_manager_dedup_language_and_export():
    with tempfile.TemporaryDirectory() as tmp:
        SessionLocal = _make_test_db(tmp)
        db = SessionLocal()
        try:
            src_file = os.path.join(tmp, "input.jsonl")
            rows = [
                {"id": "1", "text": "  Hello   world  "},
                {"id": "1", "text": "  Hello   world  "},  # exact duplicate
                {"id": "2", "text": "नमस्ते दुनिया"},
                {"id": "3", "text": "Aaj ka meeting 3 baje hai"},
            ]
            with open(src_file, "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

            mgr = DatasetManager(db=db, storage_root=tmp)
            imported = mgr.ingest_and_version(
                DatasetImportConfig(
                    name="test_ds",
                    version="v1",
                    modality="llm",
                    source_type="local_file",
                    source_location=src_file,
                    allowed_languages=["en", "hi", "hinglish"],
                    transformations=["strip_whitespace", "collapse_spaces"],
                    is_synthetic=False,
                )
            )
            assert imported["record_count"] == 3
            assert imported["lineage"]["exact_duplicates_removed"] == 1

            preview = mgr.preview_dataset(imported["dataset_id"], limit=2)
            assert len(preview["preview_records"]) == 2

            exported_csv = mgr.export_dataset(imported["dataset_id"], fmt="csv")
            assert os.path.exists(exported_csv)
        finally:
            db.close()


def test_tts_benchmark_and_reproducibility_bundle():
    with tempfile.TemporaryDirectory() as tmp:
        wav_out = os.path.join(tmp, "synth.wav")
        tts = ToneCadenceTTSAdapter(model_name="tone_cadence_test")
        stt_eval = WaveEnergyFallbackSTTAdapter(model_name="stt_eval_test")
        runner = BenchmarkRunner()

        report = runner.run_tts_benchmark(
            tts_adapter=tts,
            prompts=[{"id": "p1", "text": "Test prompt 123", "language": "en", "category": "numbers"}],
            independent_stt_evaluator=stt_eval,
        )
        assert os.path.exists(wav_out) is False  # output written under data/processed/tts_audio
        assert report["modality"] == "tts"
        assert "MOS" in report["quality_disclaimer"]
        assert report["summary"]["samples"] == 1

        bundle = build_reproducibility_bundle(
            experiment_id="exp_1",
            dataset_name="ds_a",
            dataset_version="v1",
            sample_ids=["s1", "s2"],
            model_id="tone_cadence_test",
            model_version="1.0",
            model_params={"sample_rate": 16000},
            prompt_config={"language": "en"},
            runtime_config={"streaming": False},
            seed=42,
        )
        assert len(bundle["reproducibility_hash"]) == 64


def test_failure_scenarios_and_load_runner():
    with tempfile.TemporaryDirectory() as tmp:
        SessionLocal = _make_test_db(tmp)
        db = SessionLocal()
        try:
            dlq = FailureIsolationStore(dlq_path=os.path.join(tmp, "dlq.jsonl"))
            fail_runner = FailureScenarioRunner(db=db, dlq_store=dlq)
            fail_res = fail_runner.run_all_seven_scenarios()
            assert fail_res["total_scenarios"] == 7
            assert fail_res["all_handled_gracefully"] is True

            load_runner = LoadBenchmarkRunner()
            load_res = asyncio.run(
                load_runner.run_load_suite(
                    config=LoadTestConfig(concurrency_levels=[1, 5], requests_per_level=5),
                    prompts=["Hello benchmark"],
                    invoke_fn=lambda p, s: {"network_ms": 0.2, "model_inference_ms": 1.0, "estimated_cost_usd": 0.0},
                )
            )
            assert "1" in load_res["levels"] and "5" in load_res["levels"]
            assert load_res["levels"]["1"]["total_requests"] == 5
        finally:
            db.close()


def test_fastapi_endpoints():
    with tempfile.TemporaryDirectory() as tmp:
        SessionLocal = _make_test_db(tmp)

        def override_get_db():
            db = SessionLocal()
            try:
                yield db
            finally:
                db.close()

        app.dependency_overrides[get_db] = override_get_db
        try:
            client = TestClient(app)
            h = client.get("/health")
            assert h.status_code == 200
            assert h.json()["status"] == "ok"

            job_resp = client.post(
                "/jobs",
                json={"job_type": "smoke", "idempotency_key": "idem-test-1", "payload": {"k": "v"}},
            )
            assert job_resp.status_code == 200
            job_id = job_resp.json()["job_id"]

            replay_resp = client.post(
                "/jobs",
                json={"job_type": "smoke", "idempotency_key": "idem-test-1", "payload": {"k": "v"}},
            )
            assert replay_resp.json()["idempotent_replay"] is True

            fetched = client.get(f"/jobs/{job_id}")
            assert fetched.status_code == 200
        finally:
            app.dependency_overrides.clear()
