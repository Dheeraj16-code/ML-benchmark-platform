import ipaddress
import socket
from urllib.parse import urlparse
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized configuration loaded from environment variables."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_env: str = "development"
    log_level: str = "INFO"
    api_key: str = "change-me-local-dev-key"

    database_url: str = "postgresql+psycopg2://mlbench:mlbench_pass@postgres:5432/ml_benchmark"
    redis_url: str = "redis://redis:6379/0"
    celery_broker_url: str = "redis://redis:6379/0"
    celery_result_backend: str = "redis://redis:6379/1"

    max_crawl_pages: int = 25
    max_concurrency_limit: int = 25
    request_timeout_seconds: int = 15


settings = Settings()


def validate_safe_url(raw_url: str) -> str:
    """Block non-HTTP(S) schemes and private/loopback/link-local IPs to prevent SSRF."""
    parsed = urlparse(raw_url.strip())
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("Only http and https URLs are allowed.")
    if not parsed.hostname:
        raise ValueError("URL must include a valid hostname.")

    hostname = parsed.hostname.lower()
    if hostname in {"localhost", "metadata.google.internal"}:
        raise ValueError("Access to local or metadata hostnames is blocked.")

    try:
        addr_info = socket.getaddrinfo(hostname, None)
        for info in addr_info:
            ip_str = info[4][0]
            ip_obj = ipaddress.ip_address(ip_str)
            if (
                ip_obj.is_private
                or ip_obj.is_loopback
                or ip_obj.is_link_local
                or ip_obj.is_reserved
                or ip_obj.is_multicast
            ):
                raise ValueError(f"Blocked non-public target IP: {ip_str}")
    except socket.gaierror as exc:
        raise ValueError(f"Unable to resolve hostname '{hostname}'.") from exc

    return raw_url.strip()
