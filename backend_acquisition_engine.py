from __future__ import annotations

import asyncio
import hashlib
import json
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import httpx
from bs4 import BeautifulSoup

from models.schema import ScrapedRecord, ScrapingJob, create_session_factory
from security.ssrf import SSRFPolicy, validate_url_for_ssrf

try:
    from playwright.async_api import async_playwright
    _PLAYWRIGHT_AVAILABLE = True
except Exception:
    async_playwright = None
    _PLAYWRIGHT_AVAILABLE = False

try:
    from datasets import load_dataset as _hf_load_dataset
    _HF_AVAILABLE = True
except Exception:
    _hf_load_dataset = None
    _HF_AVAILABLE = False


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def compute_content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def detect_language_tag(text: str) -> str:
    has_devanagari = any("\u0900" <= ch <= "\u097f" for ch in text)
    tokens = {tok.strip(".,!?;:\"()[]{}").lower() for tok in text.split()}
    hinglish_markers = {
        "kya", "hai", "hain", "aur", "nahi", "kar", "karna", "liye", "mein", "main",
        "hum", "tum", "aaj", "kal", "bahut", "achha", "accha", "bhi", "se", "ko", "ka", "ki"
    }
    has_hinglish = len(tokens & hinglish_markers) >= 2
    if has_devanagari and has_hinglish:
        return "hi-code-mixed"
    if has_devanagari:
        return "hi"
    if has_hinglish:
        return "hinglish"
    return "en"


@dataclass
class ProxyEndpoint:
    url: str
    region: str = "default"
    healthy: bool = True
    success_count: int = 0
    failure_count: int = 0
    avg_latency_ms: float = 0.0
    cooldown_until: float = 0.0

    def is_available(self, now: Optional[float] = None) -> bool:
        current = now if now is not None else time.monotonic()
        if not self.healthy and current >= self.cooldown_until:
            self.healthy = True
            self.failure_count = 0
        return self.healthy and current >= self.cooldown_until


class ProxyManager:
    """Pluggable proxy pool supporting round-robin and health-aware routing, cooldowns, and direct fallback."""

    def __init__(
        self,
        proxies: Optional[List[str]] = None,
        strategy: str = "health_aware",
        cooldown_seconds: float = 30.0,
        max_failures_before_isolate: int = 2,
        allow_direct_fallback: bool = True,
    ) -> None:
        self.strategy = strategy if strategy in ("round_robin", "health_aware") else "health_aware"
        self.cooldown_seconds = cooldown_seconds
        self.max_failures_before_isolate = max(1, max_failures_before_isolate)
        self.allow_direct_fallback = allow_direct_fallback
        self._endpoints: List[ProxyEndpoint] = [ProxyEndpoint(url=u.strip()) for u in (proxies or []) if u and u.strip()]
        self._rr_index = 0
        self._direct_stats = {"success": 0, "failure": 0, "cooldown_until": 0.0}

    def select_proxy(self) -> Optional[str]:
        now = time.monotonic()
        available = [ep for ep in self._endpoints if ep.is_available(now)]
        if available:
            if self.strategy == "round_robin":
                chosen = available[self._rr_index % len(available)]
                self._rr_index += 1
                return chosen.url
            chosen = min(available, key=lambda ep: (ep.failure_count, ep.avg_latency_ms))
            return chosen.url
        if self.allow_direct_fallback and now >= self._direct_stats["cooldown_until"]:
            return None
        if self._endpoints:
            # Last-resort least-recently-cooled proxy rather than hard failure
            fallback = min(self._endpoints, key=lambda ep: ep.cooldown_until)
            return fallback.url
        return None

    def record_success(self, proxy_url: Optional[str], latency_ms: float) -> None:
        if proxy_url is None:
            self._direct_stats["success"] += 1
            return
        for ep in self._endpoints:
            if ep.url == proxy_url:
                ep.success_count += 1
                ep.failure_count = 0
                ep.healthy = True
                ep.cooldown_until = 0.0
                ep.avg_latency_ms = (
                    latency_ms if ep.avg_latency_ms == 0.0 else round((ep.avg_latency_ms * 0.7) + (latency_ms * 0.3), 2)
                )
                return

    def record_failure(self, proxy_url: Optional[str], status_code: Optional[int] = None) -> None:
        now = time.monotonic()
        multiplier = 2.0 if status_code in (403, 407, 429, 502, 503) else 1.0
        if proxy_url is None:
            self._direct_stats["failure"] += 1
            if self._direct_stats["failure"] >= self.max_failures_before_isolate:
                self._direct_stats["cooldown_until"] = now + (self.cooldown_seconds * multiplier)
            return
        for ep in self._endpoints:
            if ep.url == proxy_url:
                ep.failure_count += 1
                if ep.failure_count >= self.max_failures_before_isolate:
                    ep.healthy = False
                    ep.cooldown_until = now + (self.cooldown_seconds * multiplier)
                return

    def health_report(self) -> Dict[str, Any]:
        now = time.monotonic()
        return {
            "strategy": self.strategy,
            "allow_direct_fallback": self.allow_direct_fallback,
            "direct": dict(self._direct_stats),
            "proxies": [
                {
                    "url": ep.url,
                    "healthy": ep.healthy,
                    "available_now": ep.is_available(now),
                    "success_count": ep.success_count,
                    "failure_count": ep.failure_count,
                    "avg_latency_ms": ep.avg_latency_ms,
                    "cooldown_remaining_s": max(0.0, round(ep.cooldown_until - now, 2)),
                }
                for ep in self._endpoints
            ],
        }


class DomainRateLimiter:
    """Enforces per-domain concurrency and minimum request interval."""

    def __init__(self, max_concurrent_per_domain: int = 2, min_interval_seconds: float = 0.25) -> None:
        self.max_concurrent_per_domain = max(1, max_concurrent_per_domain)
        self.min_interval_seconds = max(0.0, min_interval_seconds)
        self._semaphores: Dict[str, asyncio.Semaphore] = {}
        self._last_request_at: Dict[str, float] = {}
        self._lock = asyncio.Lock()

    async def _get_semaphore(self, domain: str) -> asyncio.Semaphore:
        async with self._lock:
            if domain not in self._semaphores:
                self._semaphores[domain] = asyncio.Semaphore(self.max_concurrent_per_domain)
            return self._semaphores[domain]

    async def acquire(self, url: str) -> Tuple[str, asyncio.Semaphore]:
        domain = (urlparse(url).hostname or "default").lower()
        sem = await self._get_semaphore(domain)
        await sem.acquire()
        async with self._lock:
            now = time.monotonic()
            prev = self._last_request_at.get(domain, 0.0)
            wait_for = self.min_interval_seconds - (now - prev)
            if wait_for > 0:
                await asyncio.sleep(wait_for)
            self._last_request_at[domain] = time.monotonic()
        return domain, sem


class RobotsGuard:
    """Fetches and caches robots.txt rules for target domains when permitted."""

    def __init__(self, user_agent: str = "MLBenchmarkBot/1.0", respect_robots: bool = True) -> None:
        self.user_agent = user_agent
        self.respect_robots = respect_robots
        self._parsers: Dict[str, Optional[RobotFileParser]] = {}

    async def is_allowed(self, client: httpx.AsyncClient, target_url: str, ssrf_policy: SSRFPolicy) -> bool:
        if not self.respect_robots:
            return True
        parsed = urlparse(target_url)
        if not parsed.scheme or not parsed.netloc:
            return False
        origin = f"{parsed.scheme}://{parsed.netloc}"
        if origin in self._parsers:
            parser = self._parsers[origin]
            return True if parser is None else parser.can_fetch(self.user_agent, target_url)

        robots_url = f"{origin}/robots.txt"
        try:
            validate_url_for_ssrf(robots_url, policy=ssrf_policy)
            resp = await client.get(robots_url, timeout=5.0)
            if resp.status_code == 200 and resp.text:
                rp = RobotFileParser()
                rp.parse(resp.text.splitlines())
                self._parsers[origin] = rp
                return rp.can_fetch(self.user_agent, target_url)
        except Exception:
            pass
        self._parsers[origin] = None
        return True


@dataclass
class ScrapeJobConfig:
    source_type: str  # static_html | browser_js | api_dataset
    seed_url: str
    dataset_version: str = "v1.0.0"
    max_pages: int = 10
    max_records: int = 500
    follow_links: bool = True
    css_selector: str = "article, p, li, h1, h2, h3"
    api_items_path: Optional[str] = None
    api_text_field: str = "text"
    hf_dataset_name: Optional[str] = None
    hf_split: str = "train"
    hf_text_field: str = "text"
    license_label: str = "public-or-permitted"
    timeout_seconds: float = 15.0
    max_retries: int = 3
    rate_limit_interval: float = 0.2
    user_agent: str = "MLBenchmarkResearchBot/1.0"
    respect_robots: bool = True
    synthetic_items: Optional[List[Dict[str, Any]]] = None
    custom_fetcher: Optional[Callable[[str, str], Dict[str, Any]]] = None
    seen_urls: List[str] = field(default_factory=list)
    queue_urls: List[str] = field(default_factory=list)
    pages_completed: int = 0


def _extract_json_path(data: Any, dot_path: Optional[str]) -> Any:
    if not dot_path:
        return data
    current = data
    for part in dot_path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        elif isinstance(current, list) and part.isdigit():
            idx = int(part)
            current = current[idx] if 0 <= idx < len(current) else []
        else:
            return []
    return current


class AcquisitionEngine:
    """
    Async multi-source acquisition engine with SSRF protection, proxy management,
    robots.txt + rate limits, URL & SHA-256 content deduplication, and atomic checkpointing.
    """

    def __init__(
        self,
        proxy_manager: Optional[ProxyManager] = None,
        rate_limiter: Optional[DomainRateLimiter] = None,
        ssrf_policy: Optional[SSRFPolicy] = None,
    ) -> None:
        self.proxy_manager = proxy_manager or ProxyManager()
        self.rate_limiter = rate_limiter or DomainRateLimiter()
        self.ssrf_policy = ssrf_policy or SSRFPolicy()

    async def _fetch_static_html(
        self,
        client: httpx.AsyncClient,
        url: str,
        cfg: ScrapeJobConfig,
    ) -> Tuple[str, List[str]]:
        proxy_url = self.proxy_manager.select_proxy()
        t0 = time.perf_counter()
        last_exc: Optional[Exception] = None

        for attempt in range(cfg.max_retries + 1):
            try:
                async with httpx.AsyncClient(
                    proxy=proxy_url,
                    timeout=cfg.timeout_seconds,
                    follow_redirects=False,
                    headers={"User-Agent": cfg.user_agent},
                ) as req_client:
                    resp = await req_client.get(url)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if resp.status_code in (429, 502, 503, 504):
                    self.proxy_manager.record_failure(proxy_url, status_code=resp.status_code)
                    raise httpx.HTTPStatusError(
                        f"Transient HTTP {resp.status_code}",
                        request=resp.request,
                        response=resp,
                    )
                resp.raise_for_status()
                self.proxy_manager.record_success(proxy_url, elapsed_ms)

                soup = BeautifulSoup(resp.text, "html.parser")
                for tag in soup(["script", "style", "noscript"]):
                    tag.decompose()

                nodes = soup.select(cfg.css_selector) if cfg.css_selector else soup.find_all("p")
                chunks = [node.get_text(" ", strip=True) for node in nodes]
                text = "\n".join([c for c in chunks if len(c) >= 15])
                if not text:
                    text = soup.get_text(" ", strip=True)

                links: List[str] = []
                if cfg.follow_links:
                    base_domain = (urlparse(url).hostname or "").lower()
                    for anchor in soup.find_all("a", href=True):
                        joined = urljoin(url, anchor["href"]).split("#", 1)[0]
                        if joined.startswith(("http://", "https://")):
                            if (urlparse(joined).hostname or "").lower() == base_domain:
                                links.append(joined)
                return text, links
            except Exception as exc:
                last_exc = exc
                self.proxy_manager.record_failure(proxy_url)
                if attempt < cfg.max_retries:
                    delay = min(10.0, (0.35 * (2 ** attempt)) + random.uniform(0.0, 0.25))
                    await asyncio.sleep(delay)
                    proxy_url = self.proxy_manager.select_proxy()

        raise RuntimeError(f"Static HTML fetch failed for '{url}': {last_exc}")

    async def _fetch_browser_js(self, url: str, cfg: ScrapeJobConfig) -> Tuple[str, List[str]]:
        if not _PLAYWRIGHT_AVAILABLE:
            async with httpx.AsyncClient(timeout=cfg.timeout_seconds) as client:
                return await self._fetch_static_html(client, url, cfg)

        proxy_url = self.proxy_manager.select_proxy()
        t0 = time.perf_counter()
        try:
            async with async_playwright() as p:
                launch_kwargs: Dict[str, Any] = {"headless": True}
                if proxy_url:
                    launch_kwargs["proxy"] = {"server": proxy_url}
                browser = await p.chromium.launch(**launch_kwargs)
                try:
                    page = await browser.new_page(user_agent=cfg.user_agent)
                    page.set_default_timeout(int(cfg.timeout_seconds * 1000))
                    await page.goto(url, wait_until="networkidle")
                    html_content = await page.content()
                finally:
                    await browser.close()

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.proxy_manager.record_success(proxy_url, elapsed_ms)
            soup = BeautifulSoup(html_content, "html.parser")
            for tag in soup(["script", "style", "noscript"]):
                tag.decompose()
            nodes = soup.select(cfg.css_selector) if cfg.css_selector else soup.find_all("p")
            text = "\n".join([n.get_text(" ", strip=True) for n in nodes if len(n.get_text(" ", strip=True)) >= 15])
            if not text:
                text = soup.get_text(" ", strip=True)
            return text, []
        except Exception as exc:
            self.proxy_manager.record_failure(proxy_url)
            raise RuntimeError(f"Browser JS fetch failed for '{url}': {exc}") from exc

    async def _fetch_api_records(self, url: str, cfg: ScrapeJobConfig) -> List[Dict[str, Any]]:
        if cfg.hf_dataset_name and _HF_AVAILABLE:
            ds = _hf_load_dataset(cfg.hf_dataset_name, split=cfg.hf_split)
            rows: List[Dict[str, Any]] = []
            for idx, item in enumerate(ds):
                if idx >= cfg.max_records:
                    break
                text_val = str(item.get(cfg.hf_text_field) or item.get("instruction") or item.get("question") or "")
                if text_val.strip():
                    rows.append({
                        "source_url": f"hf://{cfg.hf_dataset_name}/{cfg.hf_split}#{idx}",
                        "raw_content": text_val,
                        "processed_content": text_val.strip(),
                        "provenance": {"connector": "huggingface", "dataset": cfg.hf_dataset_name, "row": idx},
                    })
            return rows

        proxy_url = self.proxy_manager.select_proxy()
        t0 = time.perf_counter()
        async with httpx.AsyncClient(
            proxy=proxy_url,
            timeout=cfg.timeout_seconds,
            follow_redirects=False,
            headers={"User-Agent": cfg.user_agent, "Accept": "application/json"},
        ) as client:
            resp = await client.get(url)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code in (429, 502, 503, 504):
            self.proxy_manager.record_failure(proxy_url, status_code=resp.status_code)
            raise RuntimeError(f"API transient failure HTTP {resp.status_code} for '{url}'")
        resp.raise_for_status()
        self.proxy_manager.record_success(proxy_url, elapsed_ms)

        payload = resp.json()
        raw_list = _extract_json_path(payload, cfg.api_items_path)
        if not isinstance(raw_list, list):
            raw_list = [payload] if isinstance(payload, dict) else []

        extracted: List[Dict[str, Any]] = []
        for idx, entry in enumerate(raw_list):
            if len(extracted) >= cfg.max_records:
                break
            if isinstance(entry, dict):
                text_val = str(entry.get(cfg.api_text_field) or entry.get("content") or entry.get("body") or json.dumps(entry))
            else:
                text_val = str(entry)
            if text_val.strip():
                extracted.append({
                    "source_url": f"{url}#item-{idx}",
                    "raw_content": text_val,
                    "processed_content": text_val.strip(),
                    "provenance": {"connector": "api_dataset", "url": url, "item_index": idx},
                })
        return extracted

    async def execute_job_async(
        self,
        job_id: str,
        database_url: Optional[str] = None,
        checkpoint_output_path: Optional[str] = None,
        should_cancel: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        SessionLocal = create_session_factory(database_url)

        with SessionLocal() as session:
            job = session.get(ScrapingJob, job_id)
            if job is None:
                raise ValueError(f"ScrapingJob '{job_id}' not found.")

            raw_cfg = dict(job.config_json or {})
            cfg = ScrapeJobConfig(
                source_type=raw_cfg.get("source_type") or job.source_type,
                seed_url=raw_cfg.get("seed_url") or job.seed_url,
                dataset_version=raw_cfg.get("dataset_version") or job.dataset_version,
                max_pages=int(raw_cfg.get("max_pages", 10)),
                max_records=int(raw_cfg.get("max_records", 500)),
                follow_links=bool(raw_cfg.get("follow_links", True)),
                css_selector=str(raw_cfg.get("css_selector", "article, p, li, h1, h2, h3")),
                api_items_path=raw_cfg.get("api_items_path"),
                api_text_field=str(raw_cfg.get("api_text_field", "text")),
                hf_dataset_name=raw_cfg.get("hf_dataset_name"),
                hf_split=str(raw_cfg.get("hf_split", "train")),
                hf_text_field=str(raw_cfg.get("hf_text_field", "text")),
                license_label=str(raw_cfg.get("license_label", "public-or-permitted")),
                timeout_seconds=float(raw_cfg.get("timeout_seconds", 15.0)),
                max_retries=int(raw_cfg.get("max_retries", 3)),
                rate_limit_interval=float(raw_cfg.get("rate_limit_interval", 0.2)),
                user_agent=str(raw_cfg.get("user_agent", "MLBenchmarkResearchBot/1.0")),
                respect_robots=bool(raw_cfg.get("respect_robots", True)),
                synthetic_items=raw_cfg.get("synthetic_items"),
            )

            # Restore checkpoint state if present
            if job.checkpoint_cursor:
                try:
                    ckpt = json.loads(job.checkpoint_cursor)
                    seen_urls: Set[str] = set(ckpt.get("seen_urls", []))
                    url_queue: List[str] = list(ckpt.get("queue_urls", []))
                    pages_done = int(ckpt.get("pages_done", job.pages_crawled or 0))
                except Exception:
                    seen_urls = set()
                    url_queue = [cfg.seed_url]
                    pages_done = int(job.pages_crawled or 0)
            else:
                seen_urls = set()
                url_queue = [cfg.seed_url]
                pages_done = 0

            # Seed known URLs and content hashes from DB so interrupted jobs never duplicate
            existing_hashes: Set[str] = {
                row[0]
                for row in session.query(ScrapedRecord.content_hash)
                .filter_by(dataset_version=job.dataset_version)
                .all()
            }
            existing_urls: Set[str] = {
                row[0]
                for row in session.query(ScrapedRecord.source_url)
                .filter_by(dataset_version=job.dataset_version)
                .all()
            }
            seen_urls.update(existing_urls)

            job.status = "running"
            session.commit()

        self.rate_limiter.min_interval_seconds = cfg.rate_limit_interval
        robots_guard = RobotsGuard(user_agent=cfg.user_agent, respect_robots=cfg.respect_robots)

        def _persist_checkpoint(status_override: Optional[str] = None) -> None:
            ckpt_payload = {
                "seen_urls": sorted(seen_urls),
                "queue_urls": url_queue,
                "pages_done": pages_done,
                "updated_at": _utcnow().isoformat(),
            }
            serialized = json.dumps(ckpt_payload)
            if checkpoint_output_path:
                ckpt_path = Path(checkpoint_output_path)
                ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                ckpt_path.write_text(serialized, encoding="utf-8")
            with SessionLocal() as s:
                j = s.get(ScrapingJob, job_id)
                if j is not None:
                    j.checkpoint_cursor = serialized
                    j.pages_crawled = pages_done
                    if status_override:
                        j.status = status_override
                    s.commit()

        def _insert_record_if_unique(candidate: Dict[str, Any]) -> bool:
            src_url = str(candidate.get("source_url") or cfg.seed_url)
            raw_text = str(candidate.get("raw_content") or "")
            proc_text = str(candidate.get("processed_content") or raw_text).strip()
            if not proc_text:
                with SessionLocal() as s:
                    j = s.get(ScrapingJob, job_id)
                    if j is not None:
                        j.records_failed += 1
                        s.commit()
                return False

            c_hash = compute_content_hash(proc_text)
            if c_hash in existing_hashes:
                return False

            lang = str(candidate.get("language") or detect_language_tag(proc_text))
            lic = str(candidate.get("license") or cfg.license_label)
            prov = dict(candidate.get("provenance") or {"source_type": cfg.source_type, "source_url": src_url})

            with SessionLocal() as s:
                already = (
                    s.query(ScrapedRecord.id)
                    .filter_by(dataset_version=cfg.dataset_version, content_hash=c_hash)
                    .first()
                )
                if already is not None:
                    existing_hashes.add(c_hash)
                    return False

                rec = ScrapedRecord(
                    job_id=job_id,
                    source_url=src_url,
                    timestamp=_utcnow(),
                    content_hash=c_hash,
                    language=lang,
                    license=lic,
                    provenance=prov,
                    raw_content=raw_text,
                    processed_content=proc_text,
                    status="processed",
                    dataset_version=cfg.dataset_version,
                    checkpoint_cursor=str(pages_done),
                )
                s.add(rec)
                j = s.get(ScrapingJob, job_id)
                if j is not None:
                    j.records_collected += 1
                s.commit()

            existing_hashes.add(c_hash)
            return True

        try:
            # 1. Deterministic/injected items path (useful for controlled testing & artifact pipelines)
            if cfg.synthetic_items:
                for idx, item in enumerate(cfg.synthetic_items):
                    if should_cancel and should_cancel():
                        _persist_checkpoint(status_override="cancelled")
                        return {"job_id": job_id, "status": "cancelled", "pages_crawled": pages_done}
                    with SessionLocal() as s:
                        j = s.get(ScrapingJob, job_id)
                        if j is not None and j.records_collected >= cfg.max_records:
                            break
                    _insert_record_if_unique(item)
                    pages_done = idx + 1
                    _persist_checkpoint()

            # 2. API / Hugging Face dataset connector
            elif cfg.source_type == "api_dataset":
                validate_url_for_ssrf(cfg.seed_url, policy=self.ssrf_policy)
                api_records = await self._fetch_api_records(cfg.seed_url, cfg)
                for idx, rec in enumerate(api_records):
                    if should_cancel and should_cancel():
                        _persist_checkpoint(status_override="cancelled")
                        return {"job_id": job_id, "status": "cancelled", "pages_crawled": pages_done}
                    with SessionLocal() as s:
                        j = s.get(ScrapingJob, job_id)
                        if j is not None and j.records_collected >= cfg.max_records:
                            break
                    _insert_record_if_unique(rec)
                    pages_done = idx + 1
                    _persist_checkpoint()

            # 3. Static HTML or JS-rendered page crawler with rate limits & robots.txt
            else:
                if not url_queue:
                    url_queue = [cfg.seed_url]

                async with httpx.AsyncClient(timeout=cfg.timeout_seconds, follow_redirects=False) as client:
                    while url_queue and pages_done < cfg.max_pages:
                        with SessionLocal() as s:
                            j = s.get(ScrapingJob, job_id)
                            if j is None:
                                break
                            if j.status == "cancelled" or (should_cancel and should_cancel()):
                                _persist_checkpoint(status_override="cancelled")
                                return {"job_id": job_id, "status": "cancelled", "pages_crawled": pages_done}
                            if j.records_collected >= cfg.max_records:
                                break

                        current_url = url_queue.pop(0)
                        if current_url in seen_urls:
                            continue
                        seen_urls.add(current_url)

                        validate_url_for_ssrf(current_url, policy=self.ssrf_policy)
                        if not await robots_guard.is_allowed(client, current_url, self.ssrf_policy):
                            _persist_checkpoint()
                            continue

                        domain, sem = await self.rate_limiter.acquire(current_url)
                        try:
                            if cfg.custom_fetcher is not None:
                                fetched_payload = cfg.custom_fetcher(current_url, cfg.source_type)
                                text = str(fetched_payload.get("raw_content") or fetched_payload.get("text") or "")
                                discovered_links = list(fetched_payload.get("links") or [])
                            elif cfg.source_type == "browser_js":
                                text, discovered_links = await self._fetch_browser_js(current_url, cfg)
                            else:
                                text, discovered_links = await self._fetch_static_html(client, current_url, cfg)

                            _insert_record_if_unique({
                                "source_url": current_url,
                                "raw_content": text,
                                "processed_content": text.strip(),
                                "provenance": {
                                    "connector": cfg.source_type,
                                    "domain": domain,
                                    "source_url": current_url,
                                },
                            })

                            for link in discovered_links:
                                if link not in seen_urls and link not in url_queue:
                                    url_queue.append(link)

                            pages_done += 1
                            _persist_checkpoint()
                        except Exception:
                            with SessionLocal() as s:
                                j = s.get(ScrapingJob, job_id)
                                if j is not None:
                                    j.records_failed += 1
                                    s.commit()
                            pages_done += 1
                            _persist_checkpoint()
                        finally:
                            sem.release()

            _persist_checkpoint(status_override="completed")
            with SessionLocal() as s:
                j = s.get(ScrapingJob, job_id)
                return {
                    "job_id": job_id,
                    "status": "completed",
                    "pages_crawled": pages_done,
                    "records_collected": j.records_collected if j else 0,
                    "records_failed": j.records_failed if j else 0,
                    "proxy_health": self.proxy_manager.health_report(),
                }

        except Exception as exc:
            _persist_checkpoint(status_override="failed")
            with SessionLocal() as s:
                j = s.get(ScrapingJob, job_id)
                if j is not None:
                    j.error_message = str(exc)
                    s.commit()
            raise

    def run_job_sync(
        self,
        job_id: str,
        database_url: Optional[str] = None,
        checkpoint_output_path: Optional[str] = None,
        should_cancel: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        return asyncio.run(
            self.execute_job_async(
                job_id=job_id,
                database_url=database_url,
                checkpoint_output_path=checkpoint_output_path,
                should_cancel=should_cancel,
            )
        )
