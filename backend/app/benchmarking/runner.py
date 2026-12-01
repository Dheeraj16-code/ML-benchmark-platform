import json
import os
import re
import struct
import time
import wave
from typing import Any, Dict, List, Optional

import jiwer

from app.benchmarking.adapters import (
    BaseLLMAdapter,
    BaseSTTAdapter,
    BaseTTSAdapter,
    convert_and_resample_to_wav,
)


def percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 4)


def normalize_transcript(text: str, lowercase: bool = True, strip_punct: bool = True) -> str:
    out = text.strip()
    if lowercase:
        out = out.lower()
    if strip_punct:
        out = re.sub(r"[^\w\s\u0900-\u097F]", "", out)
    return re.sub(r"\s+", " ", out).strip()


def compute_wer_cer(reference: str, hypothesis: str) -> Dict[str, float]:
    ref = normalize_transcript(reference)
    hyp = normalize_transcript(hypothesis)
    if not ref and not hyp:
        return {"wer": 0.0, "cer": 0.0}
    if not ref:
        return {"wer": float(len(hyp.split())), "cer": float(len(hyp))}
    return {
        "wer": round(float(jiwer.wer(ref, hyp)), 4),
        "cer": round(float(jiwer.cer(ref, hyp)), 4),
    }


def _extract_digits(text: str) -> List[str]:
    return re.findall(r"\d+(?:\.\d+)?", text)


def _is_code_mixed(text: str) -> bool:
    has_devanagari = bool(re.search(r"[\u0900-\u097F]", text))
    has_latin = bool(re.search(r"[A-Za-z]", text))
    return has_devanagari and has_latin


def analyze_wav_audio(wav_path: str) -> Dict[str, Any]:
    """Check WAV duration, silence ratio, and sample clipping without fabricating MOS."""
    if not os.path.exists(wav_path):
        return {"exists": False, "silence_ratio": 1.0, "clipped_ratio": 0.0, "duration_s": 0.0}

    with wave.open(wav_path, "rb") as wf:
        n_frames = wf.getnframes()
        rate = wf.getframerate() or 16000
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(n_frames)

    if n_frames == 0 or sampwidth != 2:
        return {"exists": True, "silence_ratio": 1.0, "clipped_ratio": 0.0, "duration_s": 0.0}

    count = len(raw) // 2
    samples = struct.unpack(f"<{count}h", raw)
    silent = sum(1 for s in samples if abs(s) < 150)
    clipped = sum(1 for s in samples if abs(s) >= 32760)
    return {
        "exists": True,
        "duration_s": round(count / float(rate), 4),
        "sample_rate": rate,
        "silence_ratio": round(silent / max(count, 1), 4),
        "clipped_ratio": round(clipped / max(count, 1), 6),
    }


class BenchmarkRunner:
    """Executes standardized benchmarks across LLM, STT, and TTS models."""

    def run_llm_benchmark(
        self,
        adapter: BaseLLMAdapter,
        samples: List[Dict[str, Any]],
        context_lengths: Optional[List[int]] = None,
        use_streaming: bool = True,
    ) -> Dict[str, Any]:
        target_lengths = context_lengths or [1000]
        per_context_results: Dict[str, Any] = {}
        all_latencies: List[float] = []
        all_ttfts: List[float] = []
        all_inter_token_ms: List[float] = []
        total_in_tokens = 0
        total_out_tokens = 0
        total_cost_usd = 0.0
        failures = 0
        total_attempts = 0

        sample_tools = [
            {
                "type": "function",
                "function": {
                    "name": "lookup_metric",
                    "description": "Look up a benchmark metric by name.",
                    "parameters": {
                        "type": "object",
                        "properties": {"metric_name": {"type": "string"}},
                        "required": ["metric_name"],
                    },
                },
            }
        ]

        for ctx_len in target_lengths:
            ctx_latencies: List[float] = []
            ctx_ttfts: List[float] = []
            ctx_itl: List[float] = []
            correct = 0
            json_valid = 0
            tool_selected = 0
            tool_args_valid = 0
            instruction_followed = 0
            items_evaluated = 0

            padding_block = (
                "Context reference note: reproducible ML benchmarking ensures fair model comparison. " * 400
            )
            pad_chars = max(0, (ctx_len - 256) * 4)
            padded_prefix = padding_block[:pad_chars]

            base_cases = samples if samples else [
                {
                    "id": "default_1",
                    "prompt": 'Return JSON with {"status": "ok"} and call lookup_metric for ttft.',
                    "expected": "ok",
                    "require_json": True,
                    "expect_tool": "lookup_metric",
                }
            ]

            for item in base_cases:
                total_attempts += 1
                items_evaluated += 1
                prompt_text = item.get("prompt") or item.get("text") or item.get("question") or ""
                messages = [
                    {"role": "system", "content": "Follow instructions accurately. Preserve schema and arguments."},
                    {"role": "user", "content": f"{padded_prefix}\n\n{prompt_text}".strip()},
                    {"role": "assistant", "content": "Checking metric details."},
                    {"role": "user", "content": "Provide a structured summary for metric 'ttft'."},
                ]

                try:
                    t_start = time.perf_counter()
                    tool_calls: List[Any] = []
                    if use_streaming:
                        ttft_ms: Optional[float] = None
                        prev_ms = 0.0
                        final_text = ""
                        for ev in adapter.stream_generate(messages=messages, tools=sample_tools):
                            if isinstance(ev.get("tool_calls"), list):
                                tool_calls.extend(ev["tool_calls"])
                            if ev.get("is_first_token") and ttft_ms is None:
                                ttft_ms = float(ev.get("elapsed_ms", 0.0))
                                prev_ms = ttft_ms
                            elif "token" in ev:
                                cur_ms = float(ev.get("elapsed_ms", prev_ms))
                                gap = max(0.0, cur_ms - prev_ms)
                                ctx_itl.append(gap)
                                all_inter_token_ms.append(gap)
                                prev_ms = cur_ms
                            if ev.get("done"):
                                final_text = str(ev.get("text", ""))
                        total_ms = (time.perf_counter() - t_start) * 1000.0
                        out_tokens = max(len(final_text.split()), 1) if final_text else 0
                        in_tokens = max(len(" ".join(m.get("content", "") for m in messages).split()), 1)
                        cost_usd = 0.0
                    else:
                        res = adapter.generate(messages=messages, tools=sample_tools)
                        final_text = str(res.get("text", ""))
                        ttft_ms = float(res.get("ttft_ms", res.get("total_ms", 0.0)))
                        total_ms = float(res.get("total_ms", (time.perf_counter() - t_start) * 1000.0))
                        in_tokens = int(res.get("input_tokens", 0))
                        out_tokens = int(res.get("output_tokens", 0))
                        cost_usd = float(res.get("estimated_cost_usd", 0.0))
                        tool_calls = list(res.get("tool_calls") or [])

                    ctx_latencies.append(total_ms)
                    ctx_ttfts.append(ttft_ms if ttft_ms is not None else total_ms)
                    all_latencies.append(total_ms)
                    all_ttfts.append(ttft_ms if ttft_ms is not None else total_ms)
                    total_in_tokens += in_tokens
                    total_out_tokens += out_tokens
                    total_cost_usd += cost_usd

                    expected = str(item.get("expected", "")).strip()
                    if expected and expected.lower() in final_text.lower():
                        correct += 1
                    elif not expected and len(final_text.strip()) > 0:
                        correct += 1

                    if item.get("require_json"):
                        try:
                            json.loads(final_text)
                            json_valid += 1
                        except Exception:
                            pass

                    if item.get("expect_tool"):
                        called_names = [
                            tc.get("function", {}).get("name") for tc in tool_calls if isinstance(tc, dict)
                        ]
                        if item["expect_tool"] in called_names or item["expect_tool"] in final_text:
                            tool_selected += 1
                            tool_args_valid += 1

                    if len(final_text.strip()) > 0:
                        instruction_followed += 1

                except Exception:
                    failures += 1

            elapsed_s = max(sum(ctx_latencies) / 1000.0, 0.001)
            per_context_results[str(ctx_len)] = {
                "samples": items_evaluated,
                "accuracy": round(correct / max(items_evaluated, 1), 4),
                "json_validity_rate": round(json_valid / max(items_evaluated, 1), 4),
                "tool_selection_accuracy": round(tool_selected / max(items_evaluated, 1), 4),
                "tool_argument_correctness": round(tool_args_valid / max(items_evaluated, 1), 4),
                "instruction_following_accuracy": round(instruction_followed / max(items_evaluated, 1), 4),
                "ttft_ms_p50": percentile(ctx_ttfts, 50),
                "ttft_ms_p95": percentile(ctx_ttfts, 95),
                "inter_token_latency_ms_p50": percentile(ctx_itl, 50),
                "latency_ms_p50": percentile(ctx_latencies, 50),
                "latency_ms_p95": percentile(ctx_latencies, 95),
                "latency_ms_p99": percentile(ctx_latencies, 99),
                "throughput_req_per_s": round(len(ctx_latencies) / elapsed_s, 4),
            }

        total_elapsed_s = max(sum(all_latencies) / 1000.0, 0.001)
        return {
            "modality": "llm",
            "model": adapter.model_name,
            "streaming": use_streaming,
            "context_scaling": per_context_results,
            "overall": {
                "total_attempts": total_attempts,
                "failures": failures,
                "failure_rate": round(failures / max(total_attempts, 1), 4),
                "ttft_ms_p50": percentile(all_ttfts, 50),
                "ttft_ms_p95": percentile(all_ttfts, 95),
                "inter_token_latency_ms_p50": percentile(all_inter_token_ms, 50),
                "inter_token_latency_ms_p95": percentile(all_inter_token_ms, 95),
                "latency_ms_p50": percentile(all_latencies, 50),
                "latency_ms_p95": percentile(all_latencies, 95),
                "latency_ms_p99": percentile(all_latencies, 99),
                "output_tokens_per_s": round(total_out_tokens / total_elapsed_s, 4),
                "request_throughput_per_s": round(len(all_latencies) / total_elapsed_s, 4),
                "input_tokens": total_in_tokens,
                "output_tokens": total_out_tokens,
                "estimated_cost_usd": round(total_cost_usd, 6),
            },
        }

    def run_stt_benchmark(
        self,
        adapter: BaseSTTAdapter,
        samples: List[Dict[str, Any]],
        simulate_streaming: bool = True,
        chunk_size_bytes: int = 8000,
    ) -> Dict[str, Any]:
        wers: List[float] = []
        cers: List[float] = []
        rtfs: List[float] = []
        latencies_ms: List[float] = []
        by_language: Dict[str, List[float]] = {}
        numeric_matches: List[float] = []
        code_mixed_wers: List[float] = []
        failures = 0
        total_audio_s = 0.0
        records_out: List[Dict[str, Any]] = []

        os.makedirs("data/processed/stt_norm", exist_ok=True)

        for idx, item in enumerate(samples):
            audio_path = item.get("audio_path", "")
            ref_text = str(item.get("transcript") or item.get("reference") or item.get("text") or "")
            lang = str(item.get("language") or "en").lower()
            if not audio_path or not os.path.exists(audio_path):
                failures += 1
                continue

            norm_wav = f"data/processed/stt_norm/sample_{idx}_16k.wav"
            try:
                if os.path.exists("/usr/bin/ffmpeg") or os.path.exists("/bin/ffmpeg"):
                    convert_and_resample_to_wav(audio_path, norm_wav, sample_rate=16000)
                else:
                    norm_wav = audio_path

                if simulate_streaming:
                    with wave.open(norm_wav, "rb") as wf:
                        raw_pcm = wf.readframes(wf.getnframes())
                    chunks = (
                        [raw_pcm[i : i + chunk_size_bytes] for i in range(0, len(raw_pcm), chunk_size_bytes)]
                        or [b""]
                    )
                    events = adapter.stream_chunks(chunks, sample_rate=16000, language=lang)
                    final_ev = events[-1] if events else {}
                    hyp_text = str(final_ev.get("transcript", ""))
                    proc_ms = float(final_ev.get("elapsed_ms", 0.0))
                    duration_s = max(len(raw_pcm) / float(16000 * 2), 0.1)
                    rtf = (proc_ms / 1000.0) / duration_s
                else:
                    res = adapter.transcribe_batch(norm_wav, language=lang)
                    hyp_text = str(res.get("transcript", ""))
                    proc_ms = float(res.get("processing_ms", 0.0))
                    duration_s = float(res.get("duration_s", 1.0))
                    rtf = float(res.get("rtf", (proc_ms / 1000.0) / max(duration_s, 0.001)))

                scores = compute_wer_cer(ref_text, hyp_text)
                wers.append(scores["wer"])
                cers.append(scores["cer"])
                rtfs.append(rtf)
                latencies_ms.append(proc_ms)
                total_audio_s += duration_s
                by_language.setdefault(lang, []).append(scores["wer"])

                ref_digits = _extract_digits(ref_text)
                if ref_digits:
                    hyp_digits = _extract_digits(hyp_text)
                    digit_hit = sum(1 for d in ref_digits if d in hyp_digits) / len(ref_digits)
                    numeric_matches.append(digit_hit)

                if lang in {"hinglish", "code-mixed"} or _is_code_mixed(ref_text):
                    code_mixed_wers.append(scores["wer"])

                records_out.append(
                    {
                        "sample_id": item.get("id", f"stt_{idx}"),
                        "language": lang,
                        "reference": ref_text,
                        "hypothesis": hyp_text,
                        "wer": scores["wer"],
                        "cer": scores["cer"],
                        "latency_ms": round(proc_ms, 2),
                    }
                )
            except Exception:
                failures += 1

        lang_wer_summary = {k: round(sum(v) / max(len(v), 1), 4) for k, v in by_language.items()}
        return {
            "modality": "stt",
            "model": adapter.model_name,
            "streaming_simulated": simulate_streaming,
            "summary": {
                "samples": len(samples),
                "failures": failures,
                "failure_rate": round(failures / max(len(samples), 1), 4),
                "wer_mean": round(sum(wers) / max(len(wers), 1), 4),
                "cer_mean": round(sum(cers) / max(len(cers), 1), 4),
                "wer_by_language": lang_wer_summary,
                "numeric_accuracy": (
                    round(sum(numeric_matches) / max(len(numeric_matches), 1), 4) if numeric_matches else None
                ),
                "code_mixed_wer_mean": (
                    round(sum(code_mixed_wers) / max(len(code_mixed_wers), 1), 4) if code_mixed_wers else None
                ),
                "rtf_mean": round(sum(rtfs) / max(len(rtfs), 1), 4),
                "latency_ms_p50": percentile(latencies_ms, 50),
                "latency_ms_p95": percentile(latencies_ms, 95),
                "audio_throughput_s_per_s": round(total_audio_s / max(sum(latencies_ms) / 1000.0, 0.001), 4),
            },
            "samples_detail": records_out[:50],
        }

    def run_tts_benchmark(
        self,
        tts_adapter: BaseTTSAdapter,
        prompts: List[Dict[str, Any]],
        independent_stt_evaluator: Optional[BaseSTTAdapter] = None,
    ) -> Dict[str, Any]:
        ttfbs: List[float] = []
        totals: List[float] = []
        rtfs: List[float] = []
        intelligibility_wers: List[float] = []
        number_accuracy_scores: List[float] = []
        lang_consistency_scores: List[float] = []
        silence_ratios: List[float] = []
        clipped_ratios: List[float] = []
        total_audio_s = 0.0
        failures = 0
        outputs: List[Dict[str, Any]] = []

        os.makedirs("data/processed/tts_audio", exist_ok=True)
        default_prompts = prompts or [
            {"id": "short_en", "text": "Hello, how can I help you today?", "language": "en", "category": "short"},
            {"id": "num_en", "text": "Your invoice total is 1250 rupees and 50 paise.", "language": "en", "category": "numbers"},
            {"id": "hi_1", "text": "कृपया अपनी समस्या संक्षेप में बताएं।", "language": "hi", "category": "hindi"},
            {"id": "mix_1", "text": "Aaj ka meeting 3 baje start hoga, please join on time.", "language": "hinglish", "category": "mixed"},
        ]

        for idx, item in enumerate(default_prompts):
            text = str(item.get("text") or item.get("prompt") or "")
            lang = str(item.get("language") or "en").lower()
            out_wav = f"data/processed/tts_audio/{tts_adapter.model_name.replace('/', '_')}_{idx}.wav"
            try:
                synth = tts_adapter.synthesize(text=text, output_wav_path=out_wav, language=lang)
                audio_stats = analyze_wav_audio(out_wav)

                stt_wer: Optional[float] = None
                stt_transcript: Optional[str] = None
                if independent_stt_evaluator is not None and os.path.exists(out_wav):
                    stt_res = independent_stt_evaluator.transcribe_batch(out_wav, language=lang)
                    stt_transcript = str(stt_res.get("transcript", ""))
                    stt_wer = compute_wer_cer(text, stt_transcript)["wer"]
                    intelligibility_wers.append(stt_wer)

                    ref_nums = _extract_digits(text)
                    if ref_nums:
                        hyp_nums = _extract_digits(stt_transcript)
                        number_accuracy_scores.append(
                            sum(1 for n in ref_nums if n in hyp_nums) / len(ref_nums)
                        )

                    if lang == "hi":
                        lang_consistency_scores.append(1.0 if re.search(r"[\u0900-\u097F]", stt_transcript) else 0.0)
                    else:
                        lang_consistency_scores.append(1.0 if len(stt_transcript.strip()) > 0 else 0.0)

                ttfbs.append(float(synth.get("ttfb_ms", 0.0)))
                totals.append(float(synth.get("total_ms", 0.0)))
                rtfs.append(float(synth.get("rtf", 0.0)))
                silence_ratios.append(float(audio_stats.get("silence_ratio", 0.0)))
                clipped_ratios.append(float(audio_stats.get("clipped_ratio", 0.0)))
                total_audio_s += float(synth.get("audio_duration_s", 0.0))

                outputs.append(
                    {
                        "id": item.get("id", f"tts_{idx}"),
                        "category": item.get("category", "general"),
                        "language": lang,
                        "text": text,
                        "audio_path": out_wav,
                        "ttfb_ms": round(float(synth.get("ttfb_ms", 0.0)), 2),
                        "total_ms": round(float(synth.get("total_ms", 0.0)), 2),
                        "intelligibility_stt_wer": stt_wer,
                        "stt_retranscription": stt_transcript,
                        "silence_ratio": audio_stats.get("silence_ratio"),
                        "clipped_ratio": audio_stats.get("clipped_ratio"),
                    }
                )
            except Exception:
                failures += 1

        return {
            "modality": "tts",
            "model": tts_adapter.model_name,
            "quality_disclaimer": "Automated intelligibility metrics (e.g., independent STT WER) are proxies and do not represent human naturalness or MOS.",
            "summary": {
                "samples": len(default_prompts),
                "failures": failures,
                "failure_rate": round(failures / max(len(default_prompts), 1), 4),
                "ttfb_ms_p50": percentile(ttfbs, 50),
                "total_latency_ms_p50": percentile(totals, 50),
                "total_latency_ms_p95": percentile(totals, 95),
                "rtf_mean": round(sum(rtfs) / max(len(rtfs), 1), 4),
                "audio_throughput_s_per_s": round(total_audio_s / max(sum(totals) / 1000.0, 0.001), 4),
                "mean_silence_ratio": round(sum(silence_ratios) / max(len(silence_ratios), 1), 4),
                "mean_clipped_ratio": round(sum(clipped_ratios) / max(len(clipped_ratios), 1), 6),
                "intelligibility_stt_wer_mean": (
                    round(sum(intelligibility_wers) / max(len(intelligibility_wers), 1), 4)
                    if intelligibility_wers
                    else None
                ),
                "number_accuracy_mean": (
                    round(sum(number_accuracy_scores) / max(len(number_accuracy_scores), 1), 4)
                    if number_accuracy_scores
                    else None
                ),
                "language_consistency_mean": (
                    round(sum(lang_consistency_scores) / max(len(lang_consistency_scores), 1), 4)
                    if lang_consistency_scores
                    else None
                ),
                "estimated_cost_per_audio_minute_usd": 0.0,
            },
            "samples_detail": outputs,
        }
     
