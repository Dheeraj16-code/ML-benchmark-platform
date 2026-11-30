import asyncio
import hashlib
import json
import os
import random
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import httpx
from bs4 import BeautifulSoup
from sqlalchemy.orm import Session

from app.acquisition.proxy_manager import ProxyRouter
from app.config import settings, validate_safe_url
from app.logging_utils import get_logger
from app.models import ScrapedRecord

logger = get_logger("acquisition.engine", settings.log_level)


@dataclass
class SourceTarget:
    url: str
    source_type: str  # static_html | browser_js | api_dataset
    language: str = "en"
    license_info: str = "public_domain_or_permissive"
    css_selector: str = "p"
    max_pages: int = 1


class BaseSourceConnector(ABC):
    @abstractmethod
    async def fetch(self, url: str, proxy: Optional[str], timeout: float) -> str:
        """Fetch raw response payload from target URL."""


class StaticHtmlConnector(BaseSourceConnector):
    async def fetch(self, url: str, proxy: Optional[str], timeout: float) -> str:
        async with httpx.AsyncClient(proxy=proxy, timeout=timeout, follow_redirects=True) as client:
            resp = await client.get(url, headers={"User-Agent": "MLBenchmarkResearchBot/1.0"})
            resp.raise_for_status()
            return resp.text


class ApiDatasetConnector(BaseSourceConnector):
    async def fetch(self, url: str, proxy: Optional[str], timeout: float) -> str:
        async with httpx.AsyncClient(proxy=proxy, timeout=timeout, follow_redirects=True) as client:
            resp = await client.get(url, headers={"Accept": "application/json", "User-Agent": "MLBenchmarkResearchBot/1.0"})
            resp.raise_for_status()
            return resp.text


class BrowserJsConnector(BaseSourceConnector):
    """Uses Playwright when Chromium is installed; falls back cleanly with clear diagnostic if unavailable."""

    async def fetch(self, url: str, proxy: Optional[str], timeout: float) -> str:
        from playwright.async_api import async_playwright

        launch_args: Dict[str, Any] = {"headless": True}
        if proxy:
            launch_args["proxy"] = {"server": proxy}

        async with async_playwright() as p:
            browser = await p.chromium.launch(**launch_args)
            try:
                page = await browser.new_page()
                await page.goto(url, timeout=int(timeout * 1000), wait_until="networkidle")
                return await page.content()
            finally:
                await browser.close()


class DistributedAcquisitionEngine:
    """Async scraper supporting 3 source types, domain rate limits, retries, dedup, and checkpoint resume."""

    def __init__(
        self,
        db: Session,
        checkpoint_path: str = "data/checkpoints/scrape_checkpoint.json",
        proxy_router: Optional[ProxyRouter] = None,
        per_domain_delay_s: float = 0.5,
        max_concurrency: int = 4,
    ):
        self.db = db
        self.checkpoint_path = checkpoint_path
        self.proxy_router = proxy_router or ProxyRouter()
        self.per_domain_delay_s = per_domain_delay_s
        self.semaphore = asyncio.Semaphore(min(max_concurrency, settings.max_concurrency_limit))
        self._domain_locks: Dict[str, asyncio.Lock] = {}
        self._last_domain_hit: Dict[str, float] = {}
        self._robots_cache: Dict[str, RobotFileParser] = {}
        self.connectors: Dict[str, BaseSourceConnector] = {
            "static_html": StaticHtmlConnector(),
            "browser_js": BrowserJsConnector(),
            "api_dataset": ApiDatasetConnector(),
        }

    def _load_checkpoint(self) -> Dict[str, Any]:
        if os.path.exists(self.checkpoint_path):
            with open(self.checkpoint_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {"completed_urls": [], "seen_hashes": []}

    def _save_checkpoint(self, state: Dict[str, Any]) -> None:
        os.makedirs(os.path.dirname(self.checkpoint_path), exist_ok=True)
        tmp_path = f"{self.checkpoint_path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)
        os.replace(tmp_path, self.checkpoint_path)

    def _is_allowed_by_robots(self, url: str) -> bool:
        parsed = urlparse(url)
        base = f"{parsed.scheme}://{parsed.netloc}"
        if base not in self._robots_cache:
            rp = RobotFileParser()
            rp.set_url(f"{base}/robots.txt")
            try:
                rp.read()
            except Exception:
                # If robots.txt is unreachable, default to permissive while respecting rate limits
                return True
            self._robots_cache[base] = rp
        return self._robots_cache[base].can_fetch("MLBenchmarkResearchBot", url)

    async def _respect_domain_rate_limit(self, domain: str) -> None:
        lock = self._domain_locks.setdefault(domain, asyncio.Lock())
        async with lock:
            elapsed = time.time() - self._last_domain_hit.get(domain, 0.0)
            if elapsed < self.per_domain_delay_s:
                await asyncio.sleep(self.per_domain_delay_s - elapsed)
            self._last_domain_hit[domain] = time.time()

    def _extract_records(self, raw_payload: str, target: SourceTarget) -> List[str]:
        if target.source_type == "api_dataset":
            data = json.loads(raw_payload)
            if isinstance(data, list):
                return [json.dumps(item, ensure_ascii=False) for item in data if item]
            if isinstance(data, dict):
                rows = data.get("rows") or data.get("items") or data.get("results") or [data]
                return [json.dumps(r, ensure_ascii=False) for r in rows if r]
            return [str(data)]

        soup = BeautifulSoup(raw_payload, "html.parser")
        extracted = [el.get_text(" ", strip=True) for el in soup.select(target.css_selector)]
        return [text for text in extracted if len(text) >= 20]

    async def _fetch_with_retries(self, target: SourceTarget, max_retries: int = 3) -> str:
        connector = self.connectors.get(target.source_type)
        if not connector:
            raise ValueError(f"Unsupported source_type: {target.source_type}")

        domain = urlparse(target.url).netloc
        for attempt in range(max_retries):
            proxy = self.proxy_router.select_proxy()
            await self._respect_domain_rate_limit(domain)
            start = time.perf_counter()
            try:
                html_or_json = await connector.fetch(
                    target.url, proxy=proxy, timeout=float(settings.request_timeout_seconds)
                )
                latency_ms = (time.perf_counter() - start) * 1000
                self.proxy_router.report_success(proxy, latency_ms)
                return html_or_json
            except Exception as exc:
                self.proxy_router.report_failure(proxy)
                if attempt == max_retries - 1:
                    raise
                backoff = (2 ** attempt) + random.uniform(0.1, 0.6)
                logger.warning(
                    f"Retrying {target.url} after failure ({exc}) in {backoff:.2f}s",
                    extra={"provider": target.source_type},
                )
                await asyncio.sleep(backoff)
        raise RuntimeError(f"Exhausted retries for {target.url}")

    async def run_batch(self, targets: List[SourceTarget], dataset_version: str = "v1") -> Dict[str, Any]:
        checkpoint = self._load_checkpoint()
        completed_urls = set(checkpoint.get("completed_urls", []))
        seen_hashes = set(checkpoint.get("seen_hashes", []))
        stats = {"inserted": 0, "skipped_url": 0, "skipped_duplicate_content": 0, "failed": 0}

        async def process_target(target: SourceTarget) -> None:
            async with self.semaphore:
                safe_url = validate_safe_url(target.url)
                if safe_url in completed_urls:
                    stats["skipped_url"] += 1
                    return
                if not self._is_allowed_by_robots(safe_url):
                    logger.info(f"Blocked by robots.txt: {safe_url}")
                    stats["failed"] += 1
                    return

                try:
                    raw_payload = await self._fetch_with_retries(target)
                    items = self._extract_records(raw_payload, target)
                    for item_text in items:
                        content_hash = hashlib.sha256(item_text.encode("utf-8")).hexdigest()
                        if content_hash in seen_hashes:
                            stats["skipped_duplicate_content"] += 1
                            continue

                        rec = ScrapedRecord(
                            source_url=safe_url,
                            source_type=target.source_type,
                            content_hash=content_hash,
                            language=target.language,
                            license_info=target.license_info,
                            provenance=f"{target.source_type}:{safe_url}",
                            status="PROCESSED",
                            dataset_version=dataset_version,
                            raw_content=item_text,
                            processed_content=" ".join(item_text.split()),
                            extra_metadata={"selector": target.css_selector},
                        )
                        self.db.add(rec)
                        seen_hashes.add(content_hash)
                        stats["inserted"] += 1

                    completed_urls.add(safe_url)
                    self.db.commit()
                    self._save_checkpoint(
                        {"completed_urls": sorted(completed_urls), "seen_hashes": sorted(seen_hashes)}
                    )
                except Exception as exc:
                    self.db.rollback()
                    stats["failed"] += 1
                    logger.error(f"Target failed {safe_url}: {exc}")

        await asyncio.gather(*(process_target(t) for t in targets))
        return {
            "stats": stats,
            "proxy_health": self.proxy_router.health_snapshot(),
            "checkpoint_file": self.checkpoint_path,
        }
