import ipaddress
import os
from typing import List
from urllib.parse import urlparse


class Settings:
    def __init__(self) -> None:
        self.app_env: str = os.getenv("APP_ENV", "development")
        self.log_level: str = os.getenv("LOG_LEVEL", "INFO").upper()
        self.api_key: str = os.getenv("API_KEY", "change-me-local-dev-key")
        self.database_url: str = os.getenv(
            "DATABASE_URL",
            "postgresql+psycopg2://mlbench:mlbench_pass@localhost:5432/ml_benchmark",
        )
        self.redis_url: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
        self.celery_broker_url: str = os.getenv("CELERY_BROKER_URL", self.redis_url)
        self.celery_result_backend: str = os.getenv("CELERY_RESULT_BACKEND", "redis://localhost:6379/1")
        self.request_timeout_seconds: int = int(os.getenv("REQUEST_TIMEOUT_SECONDS", "30"))
        self.max_concurrency_limit: int = int(os.getenv("MAX_CONCURRENCY_LIMIT", "25"))
        self.max_crawl_pages: int = int(os.getenv("MAX_CRAWL_PAGES", "5"))


settings = Settings()


def validate_safe_url(raw_url: str) -> str:
    """Block private/loopback/link-local addresses and non-HTTP(S) schemes to prevent SSRF."""
    parsed = urlparse(raw_url.strip())
    if parsed.scheme not in {"http", "https"}:
        raise ValueError(f"Unsupported URL scheme: {parsed.scheme}")
    host = parsed.hostname
    if not host:
        raise ValueError("URL must contain a valid hostname.")
    lowered = host.lower()
    if lowered in {"localhost", "metadata.google.internal"} or lowered.endswith(".local"):
        raise ValueError(f"Blocked internal or local hostname: {host}")
    try:
        addr = ipaddress.ip_address(lowered)
        if addr.is_private or addr.is_loopback or addr.is_link_local or addr.is_multicast or addr.is_reserved:
            raise ValueError(f"Blocked non-public IP address: {host}")
    except ValueError as exc:
        if "Blocked" in str(exc):
            raise
    return raw_url.strip()


def sanitize_headers(headers: dict) -> dict:
    """Redact sensitive headers before logging or returning metadata."""
    redacted_keys = {"authorization", "x-api-key", "api-key", "cookie", "set-cookie"}
    return {k: ("***REDACTED***" if k.lower() in redacted_keys else v) for k, v in headers.items()}
    
