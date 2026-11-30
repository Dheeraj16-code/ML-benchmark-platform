import hashlib
import json
import os
import random
import re
import wave
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import httpx
import pandas as pd
from sqlalchemy.orm import Session

from app.config import settings, validate_safe_url
from app.logging_utils import get_logger
from app.models import BenchmarkRun, DatasetVersion

logger = get_logger("datasets.manager", settings.log_level)

SUPPORTED_MODALITY_FORMATS = {
    "llm": {".json", ".jsonl", ".csv", ".parquet"},
    "stt": {".json", ".jsonl", ".csv", ".parquet", ".wav", ".mp3", ".flac", ".ogg"},
    "tts": {".json", ".jsonl", ".csv", ".parquet", ".wav", ".mp3", ".flac", ".ogg"},
    "multilingual": {".json", ".jsonl", ".csv", ".parquet"},
}

AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg"}


@dataclass
class DatasetImportConfig:
    name: str
    version: str
    modality: str  # llm | stt | tts | multilingual
    source_type: str  # local_file | url | huggingface
    source_location: str
    required_fields: Optional[List[str]] = None
    allowed_languages: Optional[List[str]] = None  # e.g. ["en", "hi", "hinglish"]
    transformations: Optional[List[str]] = None  # e.g. ["strip_whitespace", "collapse_spaces", "lowercase_text"]
    is_synthetic: bool = False
    sample_size: Optional[int] = None
    random_seed: int = 42
    hf_split: str = "train"
    parent_dataset_id: Optional[str] = None


class DatasetManager:
    """Manages dataset loading, schema checks, transforms, dedup, language filtering, preview, export, and lineage."""

    def __init__(self, db: Session, storage_root: str = "data/processed"):
        self.db = db
        self.storage_root = storage_root
        os.makedirs(self.storage_root, exist_ok=True)

    @staticmethod
    def detect_language_tag(text: str, explicit_lang: Optional[str] = None) -> str:
        if explicit_lang:
            norm = explicit_lang.strip().lower()
            if norm in {"en", "eng", "english"}:
                return "en"
            if norm in {"hi", "hin", "hindi"}:
                return "hi"
            if norm in {"hinglish", "hi-en", "code-mixed"}:
                return "hinglish"
            return norm

        if not text:
            return "unknown"

        devanagari_chars = len(re.findall(r"[\u0900-\u097F]", text))
        latin_words = re.findall(r"[A-Za-z]+", text.lower())
        hinglish_markers = {
            "hai", "hain", "kya", "nahi", "nhi", "aur", "mein", "main", "tum", "aap",
            "karo", "karna", "liye", "se", "ko", "ka", "ki", "ke", "bahut", "acha", "achha",
        }
        hinglish_hits = sum(1 for w in latin_words if w in hinglish_markers)

        if devanagari_chars > 0 and len(latin_words) > 0:
            return "hinglish"
        if devanagari_chars > 0:
            return "hi"
        if hinglish_hits >= 2:
            return "hinglish"
        if latin_words:
            return "en"
        return "unknown"

    @staticmethod
    def apply_transformations(record: Dict[str, Any], transformations: Optional[List[str]]) -> Dict[str, Any]:
        """Apply configurable text/field transformations without mutating original keys unpredictably."""
        if not transformations:
            return record
        updated = dict(record)
        for key in ("text", "prompt", "question", "transcript", "sentence", "processed_content"):
            val = updated.get(key)
            if not isinstance(val, str):
                continue
            for step in transformations:
                if step == "strip_whitespace":
                    val = val.strip()
                elif step == "collapse_spaces":
                    val = re.sub(r"\s+", " ", val).strip()
                elif step == "lowercase_text":
                    val = val.lower()
            updated[key] = val
        return updated

    @staticmethod
    def _inspect_audio_file(path: str) -> Dict[str, Any]:
        info: Dict[str, Any] = {
            "id": f"audio_{hashlib.sha256(path.encode()).hexdigest()[:12]}",
            "audio_path": os.path.abspath(path),
            "file_size_bytes": os.path.getsize(path),
        }
        if path.lower().endswith(".wav"):
            try:
                with wave.open(path, "rb") as wf:
                    frames = wf.getnframes()
                    rate = wf.getframerate() or 16000
                    info["channels"] = wf.getnchannels()
                    info["sample_rate"] = rate
                    info["duration_s"] = round(frames / float(rate), 4)
            except Exception:
                pass
        return info

    @staticmethod
    def _text_for_record(record: Dict[str, Any]) -> str:
        for key in ("text", "prompt", "question", "transcript", "sentence", "processed_content", "content"):
            val = record.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        return json.dumps(record, ensure_ascii=False)

    @staticmethod
    def _exact_hash(record: Dict[str, Any]) -> str:
        canonical = json.dumps(record, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @staticmethod
    def _token_set(text: str) -> set[str]:
        return set(re.findall(r"[\w\u0900-\u097F]+", text.lower()))

    @classmethod
    def _is_near_duplicate(cls, text: str, seen_token_sets: List[set[str]], threshold: float = 0.85) -> bool:
        curr = cls._token_set(text)
        if not curr:
            return False
        for prev in seen_token_sets:
            union_len = len(curr | prev)
            if union_len > 0 and (len(curr & prev) / union_len) >= threshold:
                return True
        return False

    def _load_records_from_local_or_url(self, config: DatasetImportConfig) -> List[Dict[str, Any]]:
        path_or_url = config.source_location
        if config.source_type == "url":
            safe_url = validate_safe_url(path_or_url)
            parsed = urlparse(safe_url)
            ext = os.path.splitext(parsed.path)[1].lower() or ".json"
            local_tmp = os.path.join(self.storage_root, f"downloaded_{hashlib.md5(safe_url.encode()).hexdigest()}{ext}")
            with httpx.Client(timeout=float(settings.request_timeout_seconds), follow_redirects=True) as client:
                resp = client.get(safe_url)
                resp.raise_for_status()
                with open(local_tmp, "wb") as f:
                    f.write(resp.content)
            path_or_url = local_tmp

        if not os.path.exists(path_or_url):
            raise FileNotFoundError(f"Dataset source not found: {path_or_url}")

        ext = os.path.splitext(path_or_url)[1].lower()
        allowed_exts = SUPPORTED_MODALITY_FORMATS.get(config.modality, set())
        if allowed_exts and ext not in allowed_exts:
            raise ValueError(f"Unsupported file extension '{ext}' for modality '{config.modality}'.")

        if ext in AUDIO_EXTENSIONS:
            meta = self._inspect_audio_file(path_or_url)
            meta["language"] = config.allowed_languages[0] if config.allowed_languages else "en"
            return [meta]

        if ext == ".jsonl":
            records: List[Dict[str, Any]] = []
            with open(path_or_url, "r", encoding="utf-8") as f:
                for idx, line in enumerate(f):
                    if line.strip():
                        item = json.loads(line)
                        records.append(item if isinstance(item, dict) else {"id": f"row_{idx}", "text": str(item)})
            return records

        if ext == ".json":
            with open(path_or_url, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                return [d if isinstance(d, dict) else {"text": str(d)} for d in data]
            if isinstance(data, dict):
                rows = data.get("data") or data.get("rows") or data.get("items") or [data]
                return [r if isinstance(r, dict) else {"text": str(r)} for r in rows]
            raise ValueError("JSON dataset must be a list or dictionary.")

        if ext == ".csv":
            return pd.read_csv(path_or_url).to_dict(orient="records")

        if ext == ".parquet":
            return pd.read_parquet(path_or_url).to_dict(orient="records")

        raise ValueError(f"Unsupported dataset format: {ext}")

    def _load_from_huggingface(self, config: DatasetImportConfig) -> List[Dict[str, Any]]:
        from datasets import load_dataset

        ds = load_dataset(config.source_location, split=config.hf_split)
        limit = config.sample_size if (config.sample_size and config.sample_size > 0) else min(len(ds), 500)
        subset = ds.shuffle(seed=config.random_seed).select(range(min(limit, len(ds))))
        return [dict(row) for row in subset]

    def validate_schema(self, records: List[Dict[str, Any]], required_fields: Optional[List[str]]) -> Tuple[List[Dict[str, Any]], int]:
        if not required_fields:
            return records, 0
        valid: List[Dict[str, Any]] = []
        rejected = 0
        for rec in records:
            if all(rec.get(field) not in (None, "") for field in required_fields):
                valid.append(rec)
            else:
                rejected += 1
        return valid, rejected

    def ingest_and_version(self, config: DatasetImportConfig) -> Dict[str, Any]:
        if config.source_type == "huggingface":
            raw_records = self._load_from_huggingface(config)
        elif config.source_type in {"local_file", "url"}:
            raw_records = self._load_records_from_local_or_url(config)
        else:
            raise ValueError(f"Unsupported source_type: {config.source_type}")

        transformed = [self.apply_transformations(r, config.transformations) for r in raw_records]
        schema_valid, schema_rejected = self.validate_schema(transformed, config.required_fields)

        seen_exact: set[str] = set()
        seen_token_sets: List[set[str]] = []
        processed: List[Dict[str, Any]] = []
        exact_dups = 0
        near_dups = 0
        filtered_by_lang = 0
        allowed_langs = {lang.lower() for lang in (config.allowed_languages or [])}

        for idx, rec in enumerate(schema_valid):
            h = self._exact_hash(rec)
            if h in seen_exact:
                exact_dups += 1
                continue
            seen_exact.add(h)

            text_repr = self._text_for_record(rec)
            if self._is_near_duplicate(text_repr, seen_token_sets):
                near_dups += 1
                continue
            seen_token_sets.append(self._token_set(text_repr))

            lang = self.detect_language_tag(text_repr, rec.get("language"))
            if allowed_langs and lang.lower() not in allowed_langs:
                filtered_by_lang += 1
                continue

            enriched = dict(rec)
            enriched.setdefault("sample_id", f"{config.name}_{config.version}_{idx}")
            enriched["language"] = lang
            enriched["is_synthetic"] = bool(config.is_synthetic or rec.get("is_synthetic", False))
            enriched["content_hash"] = h
            processed.append(enriched)

        if config.sample_size and config.sample_size < len(processed):
            rng = random.Random(config.random_seed)
            indices = sorted(rng.sample(range(len(processed)), config.sample_size))
            processed = [processed[i] for i in indices]

        out_file = os.path.join(self.storage_root, f"{config.name}_{config.version}.jsonl")
        with open(out_file, "w", encoding="utf-8") as f:
            for item in processed:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

        lineage = {
            "source_type": config.source_type,
            "source_location": config.source_location,
            "parent_dataset_id": config.parent_dataset_id,
            "transformations": config.transformations or [],
            "random_seed": config.random_seed,
            "raw_count": len(raw_records),
            "schema_rejected": schema_rejected,
            "exact_duplicates_removed": exact_dups,
            "near_duplicates_removed": near_dups,
            "filtered_by_language": filtered_by_lang,
            "final_count": len(processed),
            "languages_present": sorted({r["language"] for r in processed}),
            "benchmark_run_ids": [],
        }

        dv = DatasetVersion(
            name=config.name,
            version=config.version,
            modality=config.modality,
            file_path=out_file,
            record_count=len(processed),
            is_synthetic=1 if config.is_synthetic else 0,
            parent_dataset_id=config.parent_dataset_id,
            lineage_json=lineage,
        )
        self.db.add(dv)
        self.db.commit()
        self.db.refresh(dv)

        return {
            "dataset_id": dv.id,
            "name": dv.name,
            "version": dv.version,
            "modality": dv.modality,
            "file_path": dv.file_path,
            "record_count": dv.record_count,
            "is_synthetic": bool(dv.is_synthetic),
            "lineage": lineage,
        }

    def preview_dataset(self, dataset_id: str, limit: int = 10, language: Optional[str] = None) -> Dict[str, Any]:
        dv = self.db.query(DatasetVersion).filter(DatasetVersion.id == dataset_id).first()
        if not dv:
            raise ValueError(f"Dataset not found: {dataset_id}")
        rows: List[Dict[str, Any]] = []
        with open(dv.file_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                item = json.loads(line)
                if language and str(item.get("language", "")).lower() != language.lower():
                    continue
                rows.append(item)
                if len(rows) >= limit:
                    break
        return {
            "dataset_id": dv.id,
            "name": dv.name,
            "version": dv.version,
            "is_synthetic": bool(dv.is_synthetic),
            "lineage": dv.lineage_json,
            "preview_records": rows,
        }

    def link_benchmark_lineage(self, dataset_id: str, benchmark_run_id: str) -> None:
        dv = self.db.query(DatasetVersion).filter(DatasetVersion.id == dataset_id).first()
        run = self.db.query(BenchmarkRun).filter(BenchmarkRun.id == benchmark_run_id).first()
        if not dv:
            return
        lineage = dict(dv.lineage_json or {})
        run_ids = list(lineage.get("benchmark_run_ids") or [])
        if benchmark_run_id not in run_ids:
            run_ids.append(benchmark_run_id)
        lineage["benchmark_run_ids"] = run_ids
        dv.lineage_json = lineage
        if run:
            cfg = dict(run.config_json or {})
            cfg.setdefault("lineage", {})
            cfg["lineage"]["dataset_id"] = dv.id
            cfg["lineage"]["dataset_name"] = dv.name
            cfg["lineage"]["dataset_version"] = dv.version
            cfg["lineage"]["source_location"] = lineage.get("source_location")
            run.config_json = cfg
        self.db.commit()

    def export_dataset(self, dataset_id: str, fmt: str = "jsonl") -> str:
        dv = self.db.query(DatasetVersion).filter(DatasetVersion.id == dataset_id).first()
        if not dv:
            raise ValueError(f"Dataset not found: {dataset_id}")

        rows: List[Dict[str, Any]] = []
        with open(dv.file_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))

        fmt_clean = fmt.lower()
        export_path = os.path.join(self.storage_root, f"{dv.name}_{dv.version}_export.{fmt_clean}")
        if fmt_clean == "jsonl":
            with open(export_path, "w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        elif fmt_clean == "json":
            with open(export_path, "w", encoding="utf-8") as f:
                json.dump(rows, f, indent=2, ensure_ascii=False)
        elif fmt_clean == "csv":
            pd.DataFrame(rows).to_csv(export_path, index=False)
        elif fmt_clean == "parquet":
            pd.DataFrame(rows).to_parquet(export_path, index=False)
        else:
            raise ValueError(f"Unsupported export format: {fmt}")

        return export_path
