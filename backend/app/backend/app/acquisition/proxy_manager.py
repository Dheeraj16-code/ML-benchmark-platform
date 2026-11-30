import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class ProxyNode:
    url: str
    healthy: bool = True
    failure_count: int = 0
    success_count: int = 0
    cooldown_until: float = 0.0
    latencies_ms: List[float] = field(default_factory=list)


class ProxyRouter:
    """Health-aware proxy router with cooldown isolation and optional direct fallback."""

    def __init__(self, proxy_urls: Optional[List[str]] = None, cooldown_seconds: int = 60, allow_direct_fallback: bool = True):
        self.nodes: Dict[str, ProxyNode] = {u: ProxyNode(url=u) for u in (proxy_urls or [])}
        self.cooldown_seconds = cooldown_seconds
        self.allow_direct_fallback = allow_direct_fallback
        self._rr_index = 0

    def select_proxy(self) -> Optional[str]:
        now = time.time()
        available = []
        for node in self.nodes.values():
            if not node.healthy and now >= node.cooldown_until:
                # Re-admit node after cooldown expires
                node.healthy = True
                node.failure_count = 0
            if node.healthy:
                available.append(node)

        if not available:
            return None if self.allow_direct_fallback else (_raise_no_proxy())

        node = available[self._rr_index % len(available)]
        self._rr_index += 1
        return node.url

    def report_success(self, proxy_url: Optional[str], latency_ms: float) -> None:
        if proxy_url and proxy_url in self.nodes:
            node = self.nodes[proxy_url]
            node.healthy = True
            node.failure_count = 0
            node.success_count += 1
            node.latencies_ms.append(latency_ms)

    def report_failure(self, proxy_url: Optional[str]) -> None:
        if proxy_url and proxy_url in self.nodes:
            node = self.nodes[proxy_url]
            node.failure_count += 1
            if node.failure_count >= 2:
                node.healthy = False
                node.cooldown_until = time.time() + self.cooldown_seconds

    def health_snapshot(self) -> List[dict]:
        now = time.time()
        return [
            {
                "proxy": n.url,
                "healthy": n.healthy,
                "failures": n.failure_count,
                "successes": n.success_count,
                "cooldown_remaining_s": max(0, round(n.cooldown_until - now, 1)),
                "avg_latency_ms": round(sum(n.latencies_ms) / len(n.latencies_ms), 2) if n.latencies_ms else None,
            }
            for n in self.nodes.values()
        ]


def _raise_no_proxy() -> str:
    raise RuntimeError("No healthy proxies available and direct fallback is disabled.")
