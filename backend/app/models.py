# backend/app/models.py
import uuid
from datetime import datetime, timezone
from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String, Text, JSON
from app.db import Base


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class JobRecord(Base):
    __tablename__ = "jobs"

    id = Column(String(64), primary_key=True, default=lambda: str(uuid.uuid4()))
    idempotency_key = Column(String(128), unique=True, nullable=True, index=True)
    job_type = Column(String(64), nullable=False)  # scrape | dataset_import | benchmark | load_test
    status = Column(String(32), nullable=False, default="QUEUED")  # QUEUED | RUNNING | COMPLETED | FAILED | CANCELLED
    progress = Column(Float, nullable=False, default=0.0)
    payload_json = Column(JSON, nullable=False, default=dict)
    result_json = Column(JSON, nullable=True)
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False)


class ScrapedRecord(Base):
    __tablename__ = "scraped_records"

    id = Column(String(64), primary_key=True, default=lambda: str(uuid.uuid4()))
    source_url = Column(Text, nullable=False)
    source_type = Column(String(32), nullable=False)  # static_html | browser_js | api_dataset
    content_hash = Column(String(64), nullable=False, index=True)
    language = Column(String(24), nullable=False, default="unknown")
    license_info = Column(String(128), nullable=False, default="public_or_unspecified")
    provenance = Column(Text, nullable=False, default="")
    status = Column(String(32), nullable=False, default="PROCESSED")
    dataset_version = Column(String(32), nullable=False, default="v1")
    raw_content = Column(Text, nullable=False)
    processed_content = Column(Text, nullable=False)
    extra_metadata = Column(JSON, nullable=False, default=dict)
    acquired_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)


class DatasetVersion(Base):
    __tablename__ = "dataset_versions"

    id = Column(String(64), primary_key=True, default=lambda: str(uuid.uuid4()))
    name = Column(String(128), nullable=False, index=True)
    version = Column(String(32), nullable=False)
    modality = Column(String(32), nullable=False)  # llm | stt | tts | multimodal
    file_path = Column(Text, nullable=False)
    record_count = Column(Integer, nullable=False, default=0)
    is_synthetic = Column(Integer, nullable=False, default=0)  # 0 = original reference, 1 = synthetic/generated
    parent_dataset_id = Column(String(64), ForeignKey("dataset_versions.id"), nullable=True)
    lineage_json = Column(JSON, nullable=False, default=dict)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)


class BenchmarkRun(Base):
    __tablename__ = "benchmark_runs"

    id = Column(String(64), primary_key=True, default=lambda: str(uuid.uuid4()))
    experiment_name = Column(String(128), nullable=False)
    modality = Column(String(32), nullable=False)  # llm | stt | tts
    model_name = Column(String(128), nullable=False)
    dataset_id = Column(String(64), ForeignKey("dataset_versions.id"), nullable=True)
    status = Column(String(32), nullable=False, default="PENDING")
    config_json = Column(JSON, nullable=False, default=dict)
    metrics_json = Column(JSON, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)
