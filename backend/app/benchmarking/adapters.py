import json
import math
import os
import struct
import subprocess
import tempfile
import time
import wave
from abc import ABC, abstractmethod
from typing import Any, Dict, Iterator, List, Optional

import httpx


def convert_and_resample_to_wav(input_path: str, output_wav_path: str, sample_rate: int = 16000) -> str:
    """Convert any audio format/sample rate into mono PCM WAV using ffmpeg."""
    os.makedirs(os.path.dirname(output_wav_path) or ".", exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        input_path,
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-sample_fmt",
        "s16",
        output_wav_path,
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return output_wav_path


class BaseLLMAdapter(ABC):
    """Unified interface for LLM providers (local runtimes, OpenAI-compatible APIs, remote endpoints)."""

    def __init__(self, model_name: str, endpoint_url: Optional[str] = None, api_key: Optional[str] = None):
        self.model_name = model_name
        self.endpoint_url = endpoint_url
        self.api_key = api_key

    @abstractmethod
    def generate(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.0,
        max_tokens: int = 256,
        seed: Optional[int] = 42,
    ) -> Dict[str, Any]:
        """Return dict with text, input_tokens, output_tokens, ttft_ms, total_ms, estimated_cost_usd."""

    @abstractmethod
    def stream_generate(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.0,
        max_tokens: int = 256,
        seed: Optional[int] = 42,
    ) -> Iterator[Dict[str, Any]]:
        """Yield token chunks with timestamps so TTFT and inter-token latency are measured live."""


class OpenAICompatibleLLMAdapter(BaseLLMAdapter):
    """Works with OpenAI-compatible servers (e.g., Ollama /v1, vLLM, local OpenAI-style endpoints)."""

    def generate(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.0,
        max_tokens: int = 256,
        seed: Optional[int] = 42,
    ) -> Dict[str, Any]:
        if not self.endpoint_url:
            raise ValueError("endpoint_url is required for OpenAICompatibleLLMAdapter.")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if seed is not None:
            payload["seed"] = seed
        if tools:
            payload["tools"] = tools

        t0 = time.perf_counter()
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(f"{self.endpoint_url.rstrip('/')}/chat/completions", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        total_ms = (time.perf_counter() - t0) * 1000.0
        choice = data["choices"][0]["message"]
        usage = data.get("usage", {})
        return {
            "text": choice.get("content") or "",
            "tool_calls": choice.get("tool_calls") or [],
            "input_tokens": int(usage.get("prompt_tokens", 0)),
            "output_tokens": int(usage.get("completion_tokens", 0)),
            "ttft_ms": total_ms,
            "total_ms": total_ms,
            "estimated_cost_usd": 0.0,
        }

    def stream_generate(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.0,
        max_tokens: int = 256,
        seed: Optional[int] = 42,
    ) -> Iterator[Dict[str, Any]]:
        if not self.endpoint_url:
            raise ValueError("endpoint_url is required for OpenAICompatibleLLMAdapter.")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        if seed is not None:
            payload["seed"] = seed
        if tools:
            payload["tools"] = tools

        start = time.perf_counter()
        first_token_seen = False
        chunks_out: List[str] = []

        with httpx.Client(timeout=60.0) as client:
            with client.stream(
                "POST", f"{self.endpoint_url.rstrip('/')}/chat/completions", headers=headers, json=payload
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    raw = line[6:].strip()
                    if raw == "[DONE]":
                        break
                    event = json.loads(raw)
                    delta = event["choices"][0].get("delta", {})
                    token_text = delta.get("content") or ""
                    now_ms = (time.perf_counter() - start) * 1000.0
                    if token_text:
                        chunks_out.append(token_text)
                        yield {
                            "token": token_text,
                            "elapsed_ms": now_ms,
                            "is_first_token": not first_token_seen,
                        }
                        first_token_seen = True

        total_ms = (time.perf_counter() - start) * 1000.0
        yield {
            "done": True,
            "text": "".join(chunks_out),
            "total_ms": total_ms,
        }


class LocalTransformersLLMAdapter(BaseLLMAdapter):
    """Local Hugging Face transformers runtime adapter (no external API required)."""

    def __init__(
        self,
        model_name: str = "google/flan-t5-small",
        endpoint_url: Optional[str] = None,
        api_key: Optional[str] = None,
    ):
        super().__init__(model_name=model_name, endpoint_url=endpoint_url, api_key=api_key)
        self._tokenizer = None
        self._model = None

    def _ensure_loaded(self):
        if self._model is None:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)

    def generate(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.0,
        max_tokens: int = 256,
        seed: Optional[int] = 42,
    ) -> Dict[str, Any]:
        self._ensure_loaded()
        prompt_parts = [f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages]
        if tools:
            prompt_parts.append(f"tools: {json.dumps(tools)}")
        prompt = "\n".join(prompt_parts)

        t0 = time.perf_counter()
        inputs = self._tokenizer(prompt, return_tensors="pt", truncation=False)
        outputs = self._model.generate(**inputs, max_new_tokens=max_tokens, do_sample=temperature > 0)
        total_ms = (time.perf_counter() - t0) * 1000.0
        text = self._tokenizer.decode(outputs[0], skip_special_tokens=True)
        in_tokens = int(inputs["input_ids"].shape[-1])
        out_tokens = int(outputs.shape[-1])
        return {
            "text": text,
            "tool_calls": [],
            "input_tokens": in_tokens,
            "output_tokens": out_tokens,
            "ttft_ms": total_ms,
            "total_ms": total_ms,
            "estimated_cost_usd": 0.0,
        }

    def stream_generate(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.0,
        max_tokens: int = 256,
        seed: Optional[int] = 42,
    ) -> Iterator[Dict[str, Any]]:
        result = self.generate(
            messages=messages, tools=tools, temperature=temperature, max_tokens=max_tokens, seed=seed
        )
        yield {"token": result["text"], "elapsed_ms": result["ttft_ms"], "is_first_token": True}
        yield {"done": True, "text": result["text"], "total_ms": result["total_ms"]}


class BaseSTTAdapter(ABC):
    """Unified Speech-to-Text interface supporting batch and chunked streaming."""

    def __init__(self, model_name: str):
        self.model_name = model_name

    @abstractmethod
    def transcribe_batch(self, audio_path: str, language: Optional[str] = None) -> Dict[str, Any]:
        """Return dict with transcript, duration_s, processing_ms, rtf, cost_usd."""

    @abstractmethod
    def stream_chunks(
        self, audio_chunks: List[bytes], sample_rate: int = 16000, language: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Process audio chunks sequentially and return partial/final events with timestamps."""


class FasterWhisperSTTAdapter(BaseSTTAdapter):
    """Local faster-whisper STT adapter when installed."""

    def __init__(self, model_name: str = "base", compute_type: str = "int8"):
        super().__init__(model_name=model_name)
        self.compute_type = compute_type
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(self.model_name, compute_type=self.compute_type)

    def transcribe_batch(self, audio_path: str, language: Optional[str] = None) -> Dict[str, Any]:
        self._ensure_model()
        t0 = time.perf_counter()
        segments, info = self._model.transcribe(audio_path, language=language)
        text = " ".join(seg.text.strip() for seg in segments).strip()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        duration_s = float(getattr(info, "duration", 0.0) or 1.0)
        return {
            "transcript": text,
            "duration_s": duration_s,
            "processing_ms": elapsed_ms,
            "rtf": (elapsed_ms / 1000.0) / max(duration_s, 0.001),
            "cost_usd": 0.0,
        }

    def stream_chunks(
        self, audio_chunks: List[bytes], sample_rate: int = 16000, language: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        start = time.perf_counter()
        events: List[Dict[str, Any]] = []
        accumulated = bytearray()
        first_partial_ms: Optional[float] = None
        last_transcript = ""

        for idx, chunk in enumerate(audio_chunks):
            accumulated.extend(chunk)
            is_last = idx == len(audio_chunks) - 1
            if is_last or idx == 0 or (idx % 3 == 0):
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
                    with wave.open(tmp.name, "wb") as wf:
                        wf.setnchannels(1)
                        wf.setsampwidth(2)
                        wf.setframerate(sample_rate)
                        wf.writeframes(bytes(accumulated))
                    res = self.transcribe_batch(tmp.name, language=language)
                    last_transcript = str(res.get("transcript", ""))

            elapsed_ms = (time.perf_counter() - start) * 1000.0
            if first_partial_ms is None and last_transcript:
                first_partial_ms = elapsed_ms

            events.append(
                {
                    "chunk_index": idx,
                    "is_final": is_last,
                    "transcript": last_transcript,
                    "elapsed_ms": elapsed_ms,
                    "ttft_partial_ms": first_partial_ms,
                }
            )
        return events


class WaveEnergyFallbackSTTAdapter(BaseSTTAdapter):
    """Lightweight deterministic fallback STT adapter when optional heavy audio packages are not installed."""

    def transcribe_batch(self, audio_path: str, language: Optional[str] = None) -> Dict[str, Any]:
        t0 = time.perf_counter()
        duration_s = 1.0
        if os.path.exists(audio_path) and audio_path.lower().endswith(".wav"):
            with wave.open(audio_path, "rb") as wf:
                frames = wf.getnframes()
                rate = wf.getframerate() or 16000
                duration_s = max(frames / float(rate), 0.1)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "transcript": "",
            "duration_s": duration_s,
            "processing_ms": elapsed_ms,
            "rtf": (elapsed_ms / 1000.0) / max(duration_s, 0.001),
            "cost_usd": 0.0,
        }

    def stream_chunks(
        self, audio_chunks: List[bytes], sample_rate: int = 16000, language: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        start = time.perf_counter()
        events: List[Dict[str, Any]] = []
        total_bytes = 0
        for idx, chunk in enumerate(audio_chunks):
            total_bytes += len(chunk)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            events.append(
                {
                    "chunk_index": idx,
                    "is_final": idx == len(audio_chunks) - 1,
                    "transcript": "",
                    "bytes_received": total_bytes,
                    "elapsed_ms": elapsed_ms,
                    "ttft_partial_ms": elapsed_ms if idx == 0 else None,
                }
            )
        return events


class BaseTTSAdapter(ABC):
    """Unified Text-to-Speech adapter returning real audio file path + timing metrics."""

    def __init__(self, model_name: str):
        self.model_name = model_name

    @abstractmethod
    def synthesize(self, text: str, output_wav_path: str, language: str = "en") -> Dict[str, Any]:
        """Write WAV audio to output_wav_path and return timing/audio metadata."""


class GTTSTTSAdapter(BaseTTSAdapter):
    """Generates real speech audio via gTTS and converts it to mono 16kHz WAV via ffmpeg."""

    def synthesize(self, text: str, output_wav_path: str, language: str = "en") -> Dict[str, Any]:
        from gtts import gTTS

        lang_map = {"en": "en", "hi": "hi", "hinglish": "hi"}
        target_lang = lang_map.get(language.lower(), "en")
        os.makedirs(os.path.dirname(output_wav_path) or ".", exist_ok=True)

        t0 = time.perf_counter()
        tts = gTTS(text=text, lang=target_lang)
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp_mp3:
            mp3_path = tmp_mp3.name
        try:
            tts.save(mp3_path)
            ttfb_ms = (time.perf_counter() - t0) * 1000.0
            convert_and_resample_to_wav(mp3_path, output_wav_path, sample_rate=16000)
        finally:
            if os.path.exists(mp3_path):
                os.remove(mp3_path)

        total_ms = (time.perf_counter() - t0) * 1000.0
        duration_s = 0.5
        with wave.open(output_wav_path, "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate() or 16000
            duration_s = max(frames / float(rate), 0.1)

        return {
            "audio_path": output_wav_path,
            "ttfb_ms": ttfb_ms,
            "first_playable_ms": ttfb_ms,
            "total_ms": total_ms,
            "audio_duration_s": duration_s,
            "rtf": (total_ms / 1000.0) / duration_s,
            "cost_per_minute_usd": 0.0,
            "evaluation_note": "Automated intelligibility metrics are proxies, not human MOS.",
        }


class ToneCadenceTTSAdapter(BaseTTSAdapter):
    """Local deterministic PCM WAV synthesizer with zero network dependency."""

    def synthesize(self, text: str, output_wav_path: str, language: str = "en") -> Dict[str, Any]:
        os.makedirs(os.path.dirname(output_wav_path) or ".", exist_ok=True)
        sample_rate = 16000
        duration_s = max(min(len(text) * 0.05, 10.0), 0.5)
        num_samples = int(sample_rate * duration_s)
        freq = 220.0 if language.lower() == "en" else 260.0

        t0 = time.perf_counter()
        pcm = bytearray()
        for i in range(num_samples):
            val = int(4000 * math.sin(2.0 * math.pi * freq * (i / sample_rate)))
            pcm.extend(struct.pack("<h", val))
        ttfb_ms = (time.perf_counter() - t0) * 1000.0

        with wave.open(output_wav_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(bytes(pcm))

        total_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "audio_path": output_wav_path,
            "ttfb_ms": ttfb_ms,
            "first_playable_ms": ttfb_ms,
            "total_ms": total_ms,
            "audio_duration_s": duration_s,
            "rtf": (total_ms / 1000.0) / duration_s,
            "cost_per_minute_usd": 0.0,
            "evaluation_note": "Automated intelligibility metrics are proxies, not human MOS.",
        }
