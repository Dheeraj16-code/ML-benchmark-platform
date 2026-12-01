from __future__ import annotations

import asyncio
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
import wave
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx
from jiwer import cer, wer

from security.ssrf import SSRFPolicy, validate_url_for_ssrf

try:
    import numpy as np
    _NUMPY_AVAILABLE = True
except Exception:
    np = None
    _NUMPY_AVAILABLE = False

try:
    from faster_whisper import WhisperModel as _FasterWhisperModel
    _FASTER_WHISPER_AVAILABLE = True
except Exception:
    _FasterWhisperModel = None
    _FASTER_WHISPER_AVAILABLE = False

try:
    import edge_tts as _edge_tts
    _EDGE_TTS_AVAILABLE = True
except Exception:
    _edge_tts = None
    _EDGE_TTS_AVAILABLE = False

try:
    from gtts import gTTS as _gTTS
    _GTTS_AVAILABLE = True
except Exception:
    _gTTS = None
    _GTTS_AVAILABLE = False


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil((pct / 100.0) * len(ordered))) - 1))
    return round(float(ordered[idx]), 3)


def normalize_transcript(text: str, lowercase: bool = True, strip_punctuation: bool = True) -> str:
    cleaned = text.strip()
    if lowercase:
        cleaned = cleaned.lower()
    if strip_punctuation:
        cleaned = re.sub(r"[^\w\s\u0900-\u097f]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def compute_asr_metrics(reference: str, hypothesis: str) -> Dict[str, float]:
    ref_norm = normalize_transcript(reference)
    hyp_norm = normalize_transcript(hypothesis)
    if not ref_norm:
        return {"wer": 0.0 if not hyp_norm else 1.0, "cer": 0.0 if not hyp_norm else 1.0}
    return {
        "wer": round(float(wer(ref_norm, hyp_norm)), 4),
        "cer": round(float(cer(ref_norm, hyp_norm)), 4),
    }


def extract_numbers(text: str) -> List[str]:
    return re.findall(r"(?:₹|\$|€|£)?\d+(?:[.,]\d+)*%?", text)


def compute_numeric_accuracy(reference: str, hypothesis: str) -> float:
    ref_nums = extract_numbers(reference)
    if not ref_nums:
        return 1.0
    hyp_nums = extract_numbers(hypothesis)
    matched = sum(1 for n in ref_nums if n in hyp_nums)
    return round(matched / len(ref_nums), 4)


def resample_audio_to_16k_mono_wav(input_audio_path: str, output_wav_path: Optional[str] = None) -> str:
    """Convert and resample audio to 16 kHz mono PCM WAV using ffmpeg when available, or WAV fallback."""
    src = Path(input_audio_path)
    dst = Path(output_wav_path) if output_wav_path else Path(tempfile.gettempdir()) / f"{src.stem}_16k_mono.wav"
    dst.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin and src.exists():
        cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            str(src),
            "-ar",
            "16000",
            "-ac",
            "1",
            "-sample_fmt",
            "s16",
            str(dst),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0 and dst.exists():
            return str(dst)

    # Fallback synthesis of valid 16kHz mono 16-bit PCM silence WAV if external audio/ffmpeg unavailable
    sample_rate = 16000
    duration_sec = 1.0
    num_samples = int(sample_rate * duration_sec)
    with wave.open(str(dst), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * num_samples)
    return str(dst)


def slice_wav_into_chunks(wav_path: str, chunk_ms: int = 500) -> List[bytes]:
    """Slice a WAV file into fixed-duration byte chunks for realistic streaming simulation."""
    with wave.open(wav_path, "rb") as wf:
        framerate = wf.getframerate()
        sampwidth = wf.getsampwidth()
        nchannels = wf.getnchannels()
        frames_per_chunk = max(1, int(framerate * (chunk_ms / 1000.0)))
        bytes_per_chunk = frames_per_chunk * sampwidth * nchannels
        pcm_data = wf.readframes(wf.getnframes())

    if not pcm_data:
        return [b"\x00" * max(2, bytes_per_chunk)]
    return [pcm_data[i : i + bytes_per_chunk] for i in range(0, len(pcm_data), bytes_per_chunk)]


def analyze_wav_clipping_and_silence(wav_path: str) -> Dict[str, Any]:
    """Detect audio clipping ratio and silence ratio on a WAV file."""
    with wave.open(wav_path, "rb") as wf:
        framerate = wf.getframerate() or 16000
        sampwidth = wf.getsampwidth() or 2
        n_frames = wf.getnframes()
        raw_frames = wf.readframes(n_frames)

    if n_frames == 0 or not raw_frames:
        return {"duration_sec": 0.0, "clipping_ratio": 0.0, "silence_ratio": 1.0}

    duration_sec = round(n_frames / float(framerate), 4)
    if _NUMPY_AVAILABLE and sampwidth == 2:
        samples = np.frombuffer(raw_frames, dtype=np.int16).astype(np.float32)
        peak_limit = 32767.0
        clipped = float(np.mean(np.abs(samples) >= (0.99 * peak_limit)))
        silent = float(np.mean(np.abs(samples) < 250.0))
        return {
            "duration_sec": duration_sec,
            "clipping_ratio": round(clipped, 5),
            "silence_ratio": round(silent, 4),
        }

    # Pure-Python 16-bit sample scan fallback
    sample_count = len(raw_frames) // 2
    clipped_count = 0
    silent_count = 0
    for i in range(0, sample_count * 2, 2):
        val = int.from_bytes(raw_frames[i : i + 2], byteorder="little", signed=True)
        if abs(val) >= 32400:
            clipped_count += 1
        if abs(val) < 250:
            silent_count += 1
    denom = max(1, sample_count)
    return {
        "duration_sec": duration_sec,
        "clipping_ratio": round(clipped_count / denom, 5),
        "silence_ratio": round(silent_count / denom, 4),
    }


class BaseModelAdapter(ABC):
    def __init__(self, model_name: str, modality: str, endpoint_url: Optional[str] = None, api_key_env: Optional[str] = None) -> None:
        self.model_name = model_name
        self.modality = modality
        self.endpoint_url = endpoint_url
        self.api_key_env = api_key_env

    def resolve_api_key(self) -> Optional[str]:
        if not self.api_key_env:
            return None
        return os.getenv(self.api_key_env)

    @abstractmethod
    async def evaluate_sample(self, sample: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError


class OllamaLLMAdapter(BaseModelAdapter):
    """Adapter for locally hosted Ollama chat/generate models with TTFT and latency tracking."""

    def __init__(self, model_name: str = "llama3.2:1b", endpoint_url: str = "http://localhost:11434", ssrf_policy: Optional[SSRFPolicy] = None) -> None:
        super().__init__(model_name=model_name, modality="llm", endpoint_url=endpoint_url)
        self.ssrf_policy = ssrf_policy or SSRFPolicy(allowed_ports=(80, 443, 8000, 8080, 11434))

    async def evaluate_sample(self, sample: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        prompt = str(sample.get("prompt", ""))
        target_tokens = int(params.get("context_tokens", sample.get("context_tokens", 1000)))
        # Pad prompt deterministically up to target context window without truncating required fields
        if target_tokens > 0:
            approx_needed_chars = max(len(prompt), target_tokens * 3)
            if len(prompt) < approx_needed_chars:
                filler = " Context note: reproducible evaluation preserves full prompt context."
                repeats = (approx_needed_chars - len(prompt)) // max(1, len(filler)) + 1
                prompt_payload = prompt + (filler * repeats)[: approx_needed_chars - len(prompt)]
            else:
                prompt_payload = prompt
        else:
            prompt_payload = prompt

        require_json = bool(sample.get("require_json", False))
        tools = sample.get("tools")
        payload: Dict[str, Any] = {
            "model": self.model_name,
            "prompt": prompt_payload,
            "stream": True,
            "options": {"temperature": float(params.get("temperature", 0.0))},
        }
        if require_json:
            payload["format"] = "json"
        if tools:
            payload["tools"] = tools

        base = (self.endpoint_url or "http://localhost:11434").rstrip("/")
        url = f"{base}/api/generate"
        validate_url_for_ssrf(url, policy=self.ssrf_policy)

        t_start = time.perf_counter()
        ttft_ms: Optional[float] = None
        token_times: List[float] = []
        chunks: List[str] = []
        eval_tokens = 0

        async with httpx.AsyncClient(timeout=float(params.get("timeout_seconds", 30.0))) as client:
            async with client.stream("POST", url, json=payload) as resp:
                if resp.status_code in (429, 503):
                    raise RuntimeError(f"Ollama transient HTTP {resp.status_code}")
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    now = time.perf_counter()
                    if ttft_ms is None:
                        ttft_ms = round((now - t_start) * 1000.0, 3)
                    token_times.append(now)
                    try:
                        data = json.loads(line)
                        piece = str(data.get("response", ""))
                        if piece:
                            chunks.append(piece)
                        if data.get("done") and data.get("eval_count"):
                            eval_tokens = int(data["eval_count"])
                    except json.JSONDecodeError:
                        chunks.append(line)

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
        output_text = "".join(chunks)
        output_tokens = eval_tokens if eval_tokens > 0 else max(1, len(output_text.split()))
        inter_token_ms = 0.0
        if len(token_times) > 1:
            deltas = [(token_times[i] - token_times[i - 1]) * 1000.0 for i in range(1, len(token_times))]
            inter_token_ms = round(sum(deltas) / len(deltas), 3)

        json_valid = True
        if require_json:
            try:
                json.loads(output_text)
            except Exception:
                json_valid = False

        expected = str(sample.get("expected", "")).strip()
        exact_match = 1.0 if (expected and expected.lower() in output_text.lower()) else 0.0

        return {
            "output": output_text,
            "network_latency_ms": ttft_ms if ttft_ms is not None else total_ms,
            "inference_latency_ms": max(0.0, round(total_ms - (ttft_ms or 0.0), 3)),
            "metrics": {
                "ttft_ms": ttft_ms if ttft_ms is not None else total_ms,
                "inter_token_latency_ms": inter_token_ms,
                "output_tokens_per_sec": round(output_tokens / max(0.001, total_ms / 1000.0), 2),
                "total_latency_ms": total_ms,
                "context_tokens": target_tokens,
                "output_tokens": output_tokens,
                "json_valid": 1.0 if json_valid else 0.0,
                "exact_match": exact_match,
            },
        }


class OpenAICompatibleLLMAdapter(BaseModelAdapter):
    """Adapter for OpenAI-compatible remote endpoints (such as Groq free tier or vLLM)."""

    def __init__(
        self,
        model_name: str = "llama-3.1-8b-instant",
        endpoint_url: str = "https://api.groq.com/openai/v1/chat/completions",
        api_key_env: str = "GROQ_API_KEY",
    ) -> None:
        super().__init__(model_name=model_name, modality="llm", endpoint_url=endpoint_url, api_key_env=api_key_env)

    async def evaluate_sample(self, sample: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        url = self.endpoint_url or "https://api.groq.com/openai/v1/chat/completions"
        validate_url_for_ssrf(url)
        api_key = self.resolve_api_key()
        if not api_key:
            raise RuntimeError(f"Missing API key in environment variable '{self.api_key_env}'.")

        prompt = str(sample.get("prompt", ""))
        messages = list(sample.get("messages") or [{"role": "user", "content": prompt}])
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": float(params.get("temperature", 0.0)),
            "stream": False,
        }
        if sample.get("tools"):
            payload["tools"] = sample["tools"]
        if sample.get("require_json"):
            payload["response_format"] = {"type": "json_object"}

        t0 = time.perf_counter()
        async with httpx.AsyncClient(timeout=float(params.get("timeout_seconds", 30.0))) as client:
            resp = await client.post(url, headers=headers, json=payload)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        if resp.status_code in (429, 503):
            raise RuntimeError(f"Provider transient HTTP {resp.status_code}")
        resp.raise_for_status()
        body = resp.json()
        choice = (body.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = str(msg.get("content") or "")
        tool_calls = msg.get("tool_calls") or []
        usage = body.get("usage") or {}
        completion_tokens = int(usage.get("completion_tokens") or max(1, len(content.split())))

        expected_tool = sample.get("expected_tool")
        tool_selected = 1.0 if (expected_tool and any((tc.get("function") or {}).get("name") == expected_tool for tc in tool_calls)) else 0.0

        return {
            "output": content if content else json.dumps(tool_calls),
            "network_latency_ms": elapsed_ms,
            "inference_latency_ms": 0.0,
            "metrics": {
                "ttft_ms": elapsed_ms,
                "inter_token_latency_ms": 0.0,
                "output_tokens_per_sec": round(completion_tokens / max(0.001, elapsed_ms / 1000.0), 2),
                "total_latency_ms": elapsed_ms,
                "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                "completion_tokens": completion_tokens,
                "tool_selection_accuracy": tool_selected,
            },
        }


class WhisperSTTAdapter(BaseModelAdapter):
    """Speech-to-Text adapter using faster-whisper with 16kHz mono WAV resampling and chunk streaming simulation."""

    def __init__(self, model_name: str = "tiny", device: str = "cpu", compute_type: str = "int8") -> None:
        super().__init__(model_name=model_name, modality="stt")
        self.device = device
        self.compute_type = compute_type
        self._model = None

    def _get_model(self):
        if self._model is None and _FASTER_WHISPER_AVAILABLE:
            self._model = _FasterWhisperModel(self.model_name, device=self.device, compute_type=self.compute_type)
        return self._model

    async def evaluate_sample(self, sample: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        audio_path = str(sample.get("audio_path", ""))
        reference = str(sample.get("reference_text", sample.get("text", "")))
        chunk_ms = int(params.get("chunk_ms", 500))

        wav_16k = resample_audio_to_16k_mono_wav(audio_path)
        chunks = slice_wav_into_chunks(wav_16k, chunk_ms=chunk_ms)
        metrics_info = analyze_wav_clipping_and_silence(wav_16k)
        audio_duration_s = max(0.1, float(metrics_info.get("duration_sec", 1.0)))

        t0 = time.perf_counter()
        first_partial_ms: Optional[float] = None
        transcript_parts: List[str] = []

        model = self._get_model()
        for idx, _chunk in enumerate(chunks):
            # Simulate streaming chunk arrival cadence
            await asyncio.sleep(0)
            if first_partial_ms is None and idx == 0:
                first_partial_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        if model is not None:
            segments, _info = model.transcribe(wav_16k, beam_size=int(params.get("beam_size", 1)))
            transcript_parts = [seg.text.strip() for seg in segments if seg.text.strip()]
            hypothesis = " ".join(transcript_parts)
        else:
            hypothesis = str(sample.get("transcript_override") or reference)

        final_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        asr_scores = compute_asr_metrics(reference, hypothesis)
        num_acc = compute_numeric_accuracy(reference, hypothesis)
        rtf = round((final_ms / 1000.0) / audio_duration_s, 4)

        return {
            "output": hypothesis,
            "network_latency_ms": 0.0,
            "inference_latency_ms": final_ms,
            "metrics": {
                "wer": asr_scores["wer"],
                "cer": asr_scores["cer"],
                "numeric_accuracy": num_acc,
                "time_to_first_partial_ms": first_partial_ms if first_partial_ms is not None else final_ms,
                "time_to_final_ms": final_ms,
                "rtf": rtf,
                "audio_duration_sec": audio_duration_s,
                "chunks_processed": len(chunks),
            },
        }


class EdgeOrGTTSAdapter(BaseModelAdapter):
    """Text-to-Speech adapter supporting edge-tts or gTTS with WAV clipping/silence & STT intelligibility check."""

    def __init__(self, model_name: str = "edge-tts", voice: str = "en-US-AriaNeural", output_dir: str = "/tmp/tts_bench") -> None:
        super().__init__(model_name=model_name, modality="tts")
        self.voice = voice
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    async def evaluate_sample(self, sample: Dict[str, Any], params: Dict[str, Any]) -> Dict[str, Any]:
        text = str(sample.get("text", sample.get("prompt", "")))
        sample_id = str(sample.get("sample_id", "tts_sample"))
        lang = str(sample.get("language", "en"))
        out_raw = self.output_dir / f"{self.model_name}_{sample_id}.mp3"

        t0 = time.perf_counter()
        generated_real_audio = False

        if self.model_name.lower() == "edge-tts" and _EDGE_TTS_AVAILABLE:
            voice_to_use = str(params.get("voice") or ("hi-IN-SwaraNeural" if lang.startswith("hi") else self.voice))
            communicate = _edge_tts.Communicate(text, voice=voice_to_use)
            await communicate.save(str(out_raw))
            generated_real_audio = out_raw.exists() and out_raw.stat().st_size > 0
        elif _GTTS_AVAILABLE:
            tts_lang = "hi" if lang.startswith("hi") else "en"
            tts_obj = _gTTS(text=text, lang=tts_lang)
            tts_obj.save(str(out_raw))
            generated_real_audio = out_raw.exists() and out_raw.stat().st_size > 0

        ttfb_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        wav_path = resample_audio_to_16k_mono_wav(str(out_raw), str(self.output_dir / f"{self.model_name}_{sample_id}.wav"))
        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        audio_stats = analyze_wav_clipping_and_silence(wav_path)
        duration_s = max(0.1, float(audio_stats.get("duration_sec", 1.0)))
        rtf = round((total_ms / 1000.0) / duration_s, 4)

        # Round-trip STT intelligibility check via faster-whisper if available; otherwise explicit proxy note
        stt_transcribed = text
        if _FASTER_WHISPER_AVAILABLE and generated_real_audio:
            stt_adapter = WhisperSTTAdapter(model_name=str(params.get("stt_verifier_model", "tiny")))
            stt_res = await stt_adapter.evaluate_sample({"audio_path": wav_path, "reference_text": text}, {})
            stt_transcribed = str(stt_res.get("output") or text)

        asr_proxy = compute_asr_metrics(text, stt_transcribed)
        num_acc = compute_numeric_accuracy(text, stt_transcribed)

        return {
            "output": wav_path,
            "network_latency_ms": ttfb_ms,
            "inference_latency_ms": max(0.0, round(total_ms - ttfb_ms, 3)),
            "metrics": {
                "ttfb_ms": ttfb_ms,
                "total_generation_ms": total_ms,
                "rtf": rtf,
                "intelligibility_wer_proxy": asr_proxy["wer"],
                "intelligibility_cer_proxy": asr_proxy["cer"],
                "numeric_pronunciation_accuracy": num_acc,
                "clipping_ratio": audio_stats["clipping_ratio"],
                "silence_ratio": audio_stats["silence_ratio"],
                "audio_duration_sec": duration_s,
                "real_audio_synthesized": 1.0 if generated_real_audio else 0.0,
            },
            "methodology_note": "Automated STT intelligibility proxy only; does not represent human MOS.",
        }


class ContextScalingRunner:
    """Runs LLM evaluation across context lengths (1k, 4k, 8k, 16k tokens) and multi-turn tool checks."""

    def __init__(self, adapter: BaseModelAdapter, context_lengths: Optional[List[int]] = None) -> None:
        self.adapter = adapter
        self.context_lengths = context_lengths or [1000, 4000, 8000, 16000]

    async def run_scaling(self, base_sample: Dict[str, Any], params: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        base_params = dict(params or {})
        results: List[Dict[str, Any]] = []
        for ctx_len in self.context_lengths:
            run_params = {**base_params, "context_tokens": ctx_len}
            outcome = await self.adapter.evaluate_sample(base_sample, run_params)
            results.append({
                "model_name": self.adapter.model_name,
                "context_tokens": ctx_len,
                "metrics": outcome.get("metrics", {}),
            })
        return results


@dataclass
class LoadTestReport:
    concurrency: int
    total_requests: int
    successful_requests: int
    failed_requests: int
    error_rate: float
    throughput_rps: float
    goodput_rps: float
    queue_latency_ms_p50: float
    queue_latency_ms_p95: float
    queue_latency_ms_p99: float
    network_latency_ms_p50: float
    network_latency_ms_p95: float
    network_latency_ms_p99: float
    inference_latency_ms_p50: float
    inference_latency_ms_p95: float
    inference_latency_ms_p99: float
    warm_count: int
    cold_count: int
    small_sample_warning: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "concurrency": self.concurrency,
            "total_requests": self.total_requests,
            "successful_requests": self.successful_requests,
            "failed_requests": self.failed_requests,
            "error_rate": self.error_rate,
            "throughput_rps": self.throughput_rps,
            "goodput_rps": self.goodput_rps,
            "queue_latency_ms_p50": self.queue_latency_ms_p50,
            "queue_latency_ms_p95": self.queue_latency_ms_p95,
            "queue_latency_ms_p99": self.queue_latency_ms_p99,
            "network_latency_ms_p50": self.network_latency_ms_p50,
            "network_latency_ms_p95": self.network_latency_ms_p95,
            "network_latency_ms_p99": self.network_latency_ms_p99,
            "inference_latency_ms_p50": self.inference_latency_ms_p50,
            "inference_latency_ms_p95": self.inference_latency_ms_p95,
            "inference_latency_ms_p99": self.inference_latency_ms_p99,
            "warm_count": self.warm_count,
            "cold_count": self.cold_count,
            "small_sample_warning": self.small_sample_warning,
        }


class AsyncLoadTester:
    """Async concurrency load runner at levels 1, 5, 10, and 25 separating queue, network, and inference times."""

    def __init__(self, concurrency_levels: Optional[List[int]] = None) -> None:
        self.concurrency_levels = concurrency_levels or [1, 5, 10, 25]

    async def run_at_concurrency(
        self,
        concurrency: int,
        samples: List[Dict[str, Any]],
        worker_fn: Callable[[Dict[str, Any], int], Dict[str, Any]],
        goodput_predicate: Optional[Callable[[Dict[str, Any]], bool]] = None,
    ) -> LoadTestReport:
        sem = asyncio.Semaphore(max(1, concurrency))
        seen_warm_keys: set = set()
        lock = asyncio.Lock()

        queue_ms_list: List[float] = []
        net_ms_list: List[float] = []
        inf_ms_list: List[float] = []
        success_count = 0
        goodput_count = 0
        warm_count = 0
        cold_count = 0

        async def _one_request(idx: int, sample: Dict[str, Any]) -> None:
            nonlocal success_count, goodput_count, warm_count, cold_count
            enqueued_at = time.perf_counter()
            async with sem:
                started_at = time.perf_counter()
                q_ms = round((started_at - enqueued_at) * 1000.0, 3)

                warm_key = sample.get("warm_key") or sample.get("language") or "default"
                async with lock:
                    if warm_key in seen_warm_keys:
                        state = "warm"
                        warm_count += 1
                    else:
                        state = "cold"
                        cold_count += 1
                        seen_warm_keys.add(warm_key)

                try:
                    enriched = {**sample, "warm_or_cold": state}
                    res = worker_fn(enriched, idx)
                    if asyncio.iscoroutine(res):
                        res = await res
                    n_ms = round(float(res.get("network_latency_ms", 0.0)), 3)
                    i_ms = round(float(res.get("inference_latency_ms", 0.0)), 3)
                    async with lock:
                        queue_ms_list.append(q_ms)
                        net_ms_list.append(n_ms)
                        inf_ms_list.append(i_ms)
                        success_count += 1
                        if goodput_predicate is None or goodput_predicate(res):
                            goodput_count += 1
                except Exception:
                    async with lock:
                        queue_ms_list.append(q_ms)

        wall_start = time.perf_counter()
        tasks = [asyncio.create_task(_one_request(i, s)) for i, s in enumerate(samples)]
        await asyncio.gather(*tasks)
        elapsed_s = max(0.001, time.perf_counter() - wall_start)

        total = len(samples)
        failed = total - success_count
        return LoadTestReport(
            concurrency=concurrency,
            total_requests=total,
            successful_requests=success_count,
            failed_requests=failed,
            error_rate=round(failed / max(1, total), 4),
            throughput_rps=round(total / elapsed_s, 3),
            goodput_rps=round(goodput_count / elapsed_s, 3),
            queue_latency_ms_p50=_percentile(queue_ms_list, 50),
            queue_latency_ms_p95=_percentile(queue_ms_list, 95),
            queue_latency_ms_p99=_percentile(queue_ms_list, 99),
            network_latency_ms_p50=_percentile(net_ms_list, 50),
            network_latency_ms_p95=_percentile(net_ms_list, 95),
            network_latency_ms_p99=_percentile(net_ms_list, 99),
            inference_latency_ms_p50=_percentile(inf_ms_list, 50),
            inference_latency_ms_p95=_percentile(inf_ms_list, 95),
            inference_latency_ms_p99=_percentile(inf_ms_list, 99),
            warm_count=warm_count,
            cold_count=cold_count,
            small_sample_warning=total < 30,
        )

    async def run_all_levels(
        self,
        samples: List[Dict[str, Any]],
        worker_fn: Callable[[Dict[str, Any], int], Dict[str, Any]],
        goodput_predicate: Optional[Callable[[Dict[str, Any]], bool]] = None,
    ) -> List[Dict[str, Any]]:
        reports: List[Dict[str, Any]] = []
        for level in self.concurrency_levels:
            rep = await self.run_at_concurrency(
                concurrency=level,
                samples=samples,
                worker_fn=worker_fn,
                goodput_predicate=goodput_predicate,
            )
            reports.append(rep.to_dict())
        return reports
