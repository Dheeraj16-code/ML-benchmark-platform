import uuid
from datetime import datetime, timezone
from sqlalchemy import Column, DateTime, Float, Integer, JSON, String, Text
from app.db import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _uuid_str() -> str:
    return str(uuid.uuid4())


class JobRecord(Base):
    __tablename__ = "job_records"

    id = Column(String, primary_key=True, default=_uuid_str)
    job_type = Column(String, nullable=False, index=True)
    idempotency_key = Column(String, unique=True, nullable=True, index=True)
    correlation_id = Column(String, nullable=True, index=True)
    status = Column(String, nullable=False, default="QUEUED", index=True)
    progress = Column(Float, nullable=False, default=0.0)
    payload_json = Column(JSON, nullable=False, default=dict)
    result_json = Column(JSON, nullable=True)
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False)


class ScrapedRecord(Base):
    __tablename__ = "scraped_records"

    id = Column(String, primary_key=True, default=_uuid_str)
    source_url = Column(Text, nullable=False)
    source_type = Column(String, nullable=False, index=True)
    content_hash = Column(String(64), nullable=False, index=True)
    language = Column(String(32), nullable=False, default="en", index=True)
    license_info = Column(String(128), nullable=False, default="public_domain_or_permissive")
    provenance = Column(Text, nullable=False)
    status = Column(String(32), nullable=False, default="PROCESSED", index=True)
    dataset_version = Column(String(64), nullable=False, default="v1", index=True)
    raw_content = Column(Text, nullable=False)
    processed_content = Column(Text, nullable=False)
    extra_metadata = Column(JSON, nullable=False, default=dict)
    acquired_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)


class DatasetVersion(Base):
    __tablename__ = "dataset_versions"

    id = Column(String, primary_key=True, default=_uuid_str)
    name = Column(String(128), nullable=False, index=True)
    version = Column(String(64), nullable=False, index=True)
    modality = Column(String(32), nullable=False, index=True)
    file_path = Column(Text, nullable=False)
    record_count = Column(Integer, nullable=False, default=0)
    is_synthetic = Column(Integer, nullable=False, default=0)
    parent_dataset_id = Column(String, nullable=True)
    lineage_json = Column(JSON, nullable=False, default=dict)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)


class BenchmarkRun(Base):
    __tablename__ = "benchmark_runs"

    id = Column(String, primary_key=True, default=_uuid_str)
    name = Column(String(128), nullable=False, index=True)
    modality = Column(String(32), nullable=False, index=True)
    model_name = Column(String(128), nullable=False, index=True)
    dataset_id = Column(String, nullable=True, index=True)
    status = Column(String(32), nullable=False, default="COMPLETED", index=True)
    config_json = Column(JSON, nullable=False, default=dict)
    metrics_json = Column(JSON, nullable=False, default=dict)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)
