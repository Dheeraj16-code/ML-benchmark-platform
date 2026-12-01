import os
from pathlib import Path
from typing import Dict


def resolve_safe_path(base_dir: str, relative_or_path: str) -> str:
    """Resolve a path strictly inside base_dir to prevent directory traversal attacks."""
    base_resolved = Path(base_dir).resolve()
    raw = relative_or_path.strip()
    candidate = Path(raw)
    if candidate.is_absolute():
        target = candidate.resolve()
    else:
        target = (base_resolved / raw).resolve()

    if base_resolved != target and base_resolved not in target.parents:
        raise ValueError(f"Path escapes allowed base directory: {relative_or_path}")
    return str(target)


class TelemetryCounter:
    """Lightweight in-process observability counter for API, queue, and provider events."""

    def __init__(self) -> None:
        self.counts: Dict[str, int] = {
            "api_requests_total": 0,
            "jobs_created_total": 0,
            "jobs_cancelled_total": 0,
            "provider_errors_total": 0,
            "path_blocks_total": 0,
        }

    def inc(self, key: str, amount: int = 1) -> None:
        self.counts[key] = self.counts.get(key, 0) + amount

    def snapshot(self) -> Dict[str, int]:
        return dict(self.counts)


telemetry = TelemetryCounter()
