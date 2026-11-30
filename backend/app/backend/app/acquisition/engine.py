
import asyncio
import hashlib
import json
import os
import random
import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import httpx
from bs4 import BeautifulSoup
from sqlalchemy.orm import Session

from app.acquisition.proxy_manager import ProxyRouter
from app.config import settings, validate_safe_url
from app.logging_utils import get_logger
from app.models import DatasetVersion, ScrapedRecord

logger = get_logger("acquisition.engine", settings.log_level)


@dataclass
class SourceTarget:
    url: str
    source_type: str  # static_html | browser_js | api_dataset
    language: str = "en"
    license_info: str = "public_domain_or_permissive"
    css_selector: str = "p"
    max_pages: int = 3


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
            resp = await client.get(
                url, headers={"Accept": "application/json", "User-Agent": "MLBenchmarkResearchBot/1.0"}
            )
            resp.raise_for_status()
            return resp.text


class BrowserJsConnector(BaseSourceConnector):
    """Uses Playwright Chromium to render JavaScript-heavy pages."""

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
    """Async scraper supporting 3 source types, pagination, domain rate limits, retries, dedup, and checkpoints."""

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

    def _extract_records_and_links(
        self, raw_payload: str, page_url: str, target: SourceTarget
    ) -> tuple[List[str], List[str], int]:
        """Return (valid_records, next_same_domain_urls, incomplete_count)."""
        if target.source_type == "api_dataset":
            data = json.loads(raw_payload)
            rows = (
                data
                if isinstance(data, list)
                else (data.get("rows") or data.get("items") or data.get("results") or [data])
            )
            valid: List[str] = []
            incomplete = 0
            for item in rows:
                if isinstance(item, dict) and len(item) > 0:
                    valid.append(json.dumps(item, ensure_ascii=False))
                elif isinstance(item, str) and len(item.strip()) >= 10:
                    valid.append(item.strip())
                else:
                    incomplete += 1
            next_urls: List[str] = []
            if isinstance(data, dict) and data.get("next_url"):
                next_urls.append(str(data["next_url"]))
            return valid, next_urls, incomplete

        soup = BeautifulSoup(raw_payload, "html.parser")
        valid_texts: List[str] = []
        incomplete_count = 0
        for el in soup.select(target.css_selector):
            cleaned = " ".join(el.get_text(" ", strip=True).split())
            if len(cleaned) >= 20:
                valid_texts.append(cleaned)
            else:
                incomplete_count += 1

        base_domain = urlparse(page_url).netloc
        discovered_links: List[str] = []
        for anchor in soup.find_all("a", href=True):
            candidate = urljoin(page_url, anchor["href"].split("#")[0])
            parsed = urlparse(candidate)
            if parsed.scheme in {"http", "https"} and parsed.netloc == base_domain:
                discovered_links.append(candidate)

        return valid_texts, discovered_links, incomplete_count

    async def _fetch_with_retries(self, target: SourceTarget, url: str, max_retries: int = 3) -> str:
        connector = self.connectors.get(target.source_type)
        if not connector:
            raise ValueError(f"Unsupported source_type: {target.source_type}")

        domain = urlparse(url).netloc
        for attempt in range(max_retries):
            proxy = self.proxy_router.select_proxy()
            await self._respect_domain_rate_limit(domain)
            start = time.perf_counter()
            try:
                payload = await connector.fetch(url, proxy=proxy, timeout=float(settings.request_timeout_seconds))
                latency_ms = (time.perf_counter() - start) * 1000
                self.proxy_router.report_success(proxy, latency_ms)
                return payload
            except Exception as exc:
                self.proxy_router.report_failure(proxy)
                if attempt == max_retries - 1:
                    raise
                backoff = (2 ** attempt) + random.uniform(0.1, 0.6)
                logger.warning(
                    f"Retrying {url} after failure ({exc}) in {backoff:.2f}s",
                    extra={"provider": target.source_type},
                )
                await asyncio.sleep(backoff)
        raise RuntimeError(f"Exhausted retries for {url}")

    def _export_versioned_dataset(self, dataset_name: str, dataset_version: str) -> str:
        """Write scraped records for this version to JSONL and register a DatasetVersion row."""
        os.makedirs("data/processed", exist_ok=True)
        out_path = f"data/processed/{dataset_name}_{dataset_version}.jsonl"
        rows = (
            self.db.query(ScrapedRecord)
            .filter(ScrapedRecord.dataset_version == dataset_version)
            .order_by(ScrapedRecord.acquired_at.asc())
            .all()
        )
        with open(out_path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(
                    json.dumps(
                        {
                            "id": r.id,
                            "source_url": r.source_url,
                            "source_type": r.source_type,
                            "content_hash": r.content_hash,
                            "language": r.language,
                            "license_info": r.license_info,
                            "provenance": r.provenance,
                            "text": r.processed_content,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

        existing_dv = (
            self.db.query(DatasetVersion)
            .filter(DatasetVersion.name == dataset_name, DatasetVersion.version == dataset_version)
            .first()
        )
        if existing_dv:
            existing_dv.record_count = len(rows)
            existing_dv.file_path = out_path
        else:
            self.db.add(
                DatasetVersion(
                    name=dataset_name,
                    version=dataset_version,
                    modality="llm",
                    file_path=out_path,
                    record_count=len(rows),
                    is_synthetic=0,
                    lineage_json={"stage": "acquisition", "source_count": len({r.source_url for r in rows})},
                )
            )
        self.db.commit()
        return out_path

    async def run_batch(
        self, targets: List[SourceTarget], dataset_version: str = "v1", dataset_name: str = "scraped_corpus"
    ) -> Dict[str, Any]:
        checkpoint = self._load_checkpoint()
        completed_urls: Set[str] = set(checkpoint.get("completed_urls", []))
        seen_hashes: Set[str] = set(checkpoint.get("seen_hashes", []))
        stats = {
            "inserted": 0,
            "skipped_url": 0,
            "skipped_duplicate_content": 0,
            "incomplete_records": 0,
            "failed": 0,
        }

        async def crawl_target(target: SourceTarget) -> None:
            async with self.semaphore:
                root_url = validate_safe_url(target.url)
                max_pages = max(1, min(target.max_pages, settings.max_crawl_pages))
                queue: deque[str] = deque([root_url])
                visited_in_run: Set[str] = set()
                pages_crawled = 0

                while queue and pages_crawled < max_pages:
                    current_url = validate_safe_url(queue.popleft())
                    if current_url in visited_in_run:
                        continue
                    visited_in_run.add(current_url)

                    if current_url in completed_urls:
                        stats["skipped_url"] += 1
                        continue
                    if not self._is_allowed_by_robots(current_url):
                        logger.info(f"Blocked by robots.txt: {current_url}")
                        stats["failed"] += 1
                        continue

                    try:
                        raw_payload = await self._fetch_with_retries(target, current_url)
                        items, next_links, incomplete = self._extract_records_and_links(raw_payload, current_url, target)
                        stats["incomplete_records"] += incomplete

                        for item_text in items:
                            content_hash = hashlib.sha256(item_text.encode("utf-8")).hexdigest()
                            if content_hash in seen_hashes:
                                stats["skipped_duplicate_content"] += 1
                                continue

                            rec = ScrapedRecord(
                                source_url=current_url,
                                source_type=target.source_type,
                                content_hash=content_hash,
                                language=target.language,
                                license_info=target.license_info,
                                provenance=f"{target.source_type}:{current_url}",
                                status="PROCESSED",
                                dataset_version=dataset_version,
                                raw_content=item_text,
                                processed_content=item_text,
                                extra_metadata={"selector": target.css_selector},
                            )
                            self.db.add(rec)
                            seen_hashes.add(content_hash)
                            stats["inserted"] += 1

                        completed_urls.add(current_url)
                        pages_crawled += 1
                        self.db.commit()
                        self._save_checkpoint(
                            {"completed_urls": sorted(completed_urls), "seen_hashes": sorted(seen_hashes)}
                        )

                        for link in next_links:
                            if link not in completed_urls and link not in visited_in_run:
                                queue.append(link)
                    except Exception as exc:
                        self.db.rollback()
                        stats["failed"] += 1
                        logger.error(f"Page failed {current_url}: {exc}")

        await asyncio.gather(*(crawl_target(t) for t in targets))
        dataset_path = self._export_versioned_dataset(dataset_name, dataset_version)
        return {
            "stats": stats,
            "dataset_path": dataset_path,
            "proxy_health": self.proxy_router.health_snapshot(),
            "checkpoint_file": self.checkpoint_path,
        }
