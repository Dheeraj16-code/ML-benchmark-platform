from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Generator, Optional

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
)
from sqlalchemy.orm import DeclarativeBase, Session, relationship, sessionmaker


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _uuid_str() -> str:
    return str(uuid.uuid4())


class Base(DeclarativeBase):
    pass


class ScrapingJob(Base):
    __tablename__ = "scraping_jobs"

    id = Column(String(64), primary_key=True, default=_uuid_str)
    idempotency_key = Column(String(128), unique=True, nullable=True, index=True)
    source_type = Column(String(32), nullable=False)  # static_html | browser_js | api_dataset
    seed_url = Column(Text, nullable=False)
    dataset_version = Column(String(64), nullable=False, index=True)
    status = Column(String(32), nullable=False, default="pending", index=True)
    checkpoint_cursor = Column(Text, nullable=True)
    pages_crawled = Column(Integer, nullable=False, default=0)
    records_collected = Column(Integer, nullable=False, default=0)
    records_failed = Column(Integer, nullable=False, default=0)
    retry_count = Column(Integer, nullable=False, default=0)
    config_json = Column(JSON, nullable=False, default=dict)
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow, onupdate=_utcnow)

    records = relationship("ScrapedRecord", back_populates="job", cascade="all, delete-orphan")


class ScrapedRecord(Base):
    __tablename__ = "scraped_records"
    __table_args__ = (
        UniqueConstraint("dataset_version", "content_hash", name="uq_scraped_version_hash"),
        Index("ix_scraped_records_version_status", "dataset_version", "status"),
    )

    id = Column(String(64), primary_key=True, default=_uuid_str)
    job_id = Column(String(64), ForeignKey("scraping_jobs.id", ondelete="CASCADE"), nullable=False, index=True)
    source_url = Column(Text, nullable=False)
    timestamp = Column(DateTime(timezone=True), nullable=False, default=_utcnow, index=True)
    content_hash = Column(String(128), nullable=False, index=True)
    language = Column(String(32), nullable=False, default="unknown", index=True)
    license = Column(String(128), nullable=False, default="unspecified")
    provenance = Column(JSON, nullable=False, default=dict)
    raw_content = Column(Text, nullable=False, default="")
    processed_content = Column(Text, nullable=False, default="")
    status = Column(String(32), nullable=False, default="raw")  # raw | processed | invalid | duplicate
    dataset_version = Column(String(64), nullable=False, index=True)
    checkpoint_cursor = Column(Text, nullable=True)

    job = relationship("ScrapingJob", back_populates="records")


class Dataset(Base):
    __tablename__ = "datasets"

    id = Column(String(64), primary_key=True, default=_uuid_str)
    name = Column(String(128), unique=True, nullable=False, index=True)
    modality = Column(String(32), nullable=False, index=True)  # llm | stt | tts | multimodal
    description = Column(Text, nullable=False, default="")
    source_uri = Column(Text, nullable=True)
    default_license = Column(String(128), nullable=False, default="unspecified")
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)

    versions = relationship("DatasetVersion", back_populates="dataset", cascade="all, delete-orphan")


class DatasetVersion(Base):
    __tablename__ = "dataset_versions"
    __table_args__ = (
        UniqueConstraint("dataset_id", "version_tag", name="uq_dataset_version_tag"),
    )

    id = Column(String(64), primary_key=True, default=_uuid_str)
    dataset_id = Column(String(64), ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True)
    version_tag = Column(String(64), nullable=False, index=True)
    parent_version_id = Column(String(64), ForeignKey("dataset_versions.id"), nullable=True)
    storage_uri = Column(Text, nullable=False)
    manifest_hash = Column(String(128), nullable=False)
    record_count = Column(Integer, nullable=False, default=0)
    is_synthetic = Column(Boolean, nullable=False, default=False)
    lineage_json = Column(JSON, nullable=False, default=dict)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)

    dataset = relationship("Dataset", back_populates="versions")
    parent_version = relationship("DatasetVersion", remote_side=[id])
    experiment_runs = relationship("ExperimentRun", back_populates="dataset_version")


class RegisteredModel(Base):
    __tablename__ = "registered_models"
    __table_args__ = (
        UniqueConstraint("name", "model_version", name="uq_registered_model_name_version"),
    )

    id = Column(String(64), primary_key=True, default=_uuid_str)
    name = Column(String(128), nullable=False, index=True)
    modality = Column(String(32), nullable=False, index=True)  # llm | stt | tts
    provider = Column(String(64), nullable=False)  # ollama | groq | faster_whisper | edge_tts | piper | openai_compat
    model_version = Column(String(64), nullable=False)
    adapter_class = Column(String(128), nullable=False)
    endpoint_url = Column(Text, nullable=True)
    api_key_env_var = Column(String(128), nullable=True)  # Env variable name ONLY; never store secret values
    adapter_config = Column(JSON, nullable=False, default=dict)
    is_active = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)

    experiment_runs = relationship("ExperimentRun", back_populates="model")


class Experiment(Base):
    __tablename__ = "experiments"

    id = Column(String(64), primary_key=True, default=_uuid_str)
    name = Column(String(128), nullable=False, index=True)
    modality = Column(String(32), nullable=False, index=True)  # llm | stt | tts
    description = Column(Text, nullable=False, default="")
    prompt_config = Column(JSON, nullable=False, default=dict)
    runtime_config = Column(JSON, nullable=False, default=dict)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)

    runs = relationship("ExperimentRun", back_populates="experiment", cascade="all, delete-orphan")


class ExperimentRun(Base):
    __tablename__ = "experiment_runs"
    __table_args__ = (
        Index("ix_experiment_runs_exp_status", "experiment_id", "status"),
    )

    id = Column(String(64), primary_key=True, default=_uuid_str)
    run_id = Column(String(128), unique=True, nullable=False, index=True)
    experiment_id = Column(String(64), ForeignKey("experiments.id", ondelete="CASCADE"), nullable=False, index=True)
    dataset_version_id = Column(String(64), ForeignKey("dataset_versions.id"), nullable=False, index=True)
    model_id = Column(String(64), ForeignKey("registered_models.id"), nullable=False, index=True)
    status = Column(String(32), nullable=False, default="queued", index=True)
    params = Column(JSON, nullable=False, default=dict)
    random_seed = Column(Integer, nullable=True)
    environment_metadata = Column(JSON, nullable=False, default=dict)
    metrics = Column(JSON, nullable=False, default=dict)
    error_message = Column(Text, nullable=True)
    started_at = Column(DateTime(timezone=True), nullable=True)
    completed_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)

    experiment = relationship("Experiment", back_populates="runs")
    dataset_version = relationship("DatasetVersion", back_populates="experiment_runs")
    model = relationship("RegisteredModel", back_populates="experiment_runs")
    inference_logs = relationship("InferenceLog", back_populates="experiment_run", cascade="all, delete-orphan")


class InferenceLog(Base):
    __tablename__ = "inference_logs"
    __table_args__ = (
        Index("ix_inference_logs_run_sample", "experiment_run_id", "sample_id"),
    )

    id = Column(String(64), primary_key=True, default=_uuid_str)
    experiment_run_id = Column(String(64), ForeignKey("experiment_runs.id", ondelete="CASCADE"), nullable=False, index=True)
    sample_id = Column(String(128), nullable=False, index=True)
    queueing_latency_ms = Column(Float, nullable=False, default=0.0)
    network_latency_ms = Column(Float, nullable=False, default=0.0)
    inference_latency_ms = Column(Float, nullable=False, default=0.0)
    total_latency_ms = Column(Float, nullable=False, default=0.0)
    warm_or_cold = Column(String(16), nullable=False, default="cold")  # warm | cold
    success = Column(Boolean, nullable=False, default=True)
    error_type = Column(String(64), nullable=True)
    metrics = Column(JSON, nullable=False, default=dict)
    payload_preview = Column(JSON, nullable=False, default=dict)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)

    experiment_run = relationship("ExperimentRun", back_populates="inference_logs")


def get_database_url(override_url: Optional[str] = None) -> str:
    if override_url:
        return override_url
    return os.getenv(
        "DATABASE_URL",
        "postgresql+psycopg2://postgres:postgres@localhost:5432/ml_benchmark",
    )


def create_session_factory(database_url: Optional[str] = None) -> sessionmaker:
    url = get_database_url(database_url)
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    engine = create_engine(url, connect_args=connect_args, pool_pre_ping=True)
    Base.metadata.create_all(bind=engine)
    return sessionmaker(autocommit=False, autoflush=False, bind=engine)


_default_session_factory: Optional[sessionmaker] = None


def get_session_factory() -> sessionmaker:
    global _default_session_factory
    if _default_session_factory is None:
        _default_session_factory = create_session_factory()
    return _default_session_factory


def get_db() -> Generator[Session, None, None]:
    factory = get_session_factory()
    db = factory()
    try:
        yield db
    finally:
        db.close()
