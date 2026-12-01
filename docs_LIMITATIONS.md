# Security Threat Model, Evaluation Caveats & Engineering Trade-Offs

## 1. Security Threat Model & Mitigations

* **Untrusted Scraped & Imported Content:** External HTML pages, JSON APIs, CSV/JSONL/Parquet files, and audio streams are treated as untrusted input. HTML parsers strip active script/style blocks, malformed records are caught without crashing the batch and routed to dead-letter logs, and downstream text/audio fields are rendered safely without executing untrusted markup.
* **Server-Side Request Forgery (SSRF) Protection:** User-supplied scraping URLs and model endpoint URLs pass through `backend/security/ssrf.py` (`validate_url_for_ssrf`), which restricts schemes to `http`/`https`, rejects embedded URL credentials, blocks `localhost` and private/loopback/link-local/multicast/reserved IPv4 and IPv6 ranges (including cloud metadata endpoints like `169.254.169.254`), checks allowed ports, and resolves hostnames to verify target IPs.
* **Secret & Credential Isolation:** API keys and database credentials are supplied via environment variables (`.env`) and referenced by environment variable name (`api_key_env_var`) rather than hardcoded in source code or echoed in API responses/logs.
* **Bounded Execution & Path Safety:** Jobs enforce configurable page/record caps, timeouts, retry limits, and safe path resolution so untrusted inputs cannot trigger unbounded crawls or arbitrary filesystem access.

---

## 2. Automated Speech & TTS Evaluation Caveats

* **Intelligibility Proxy vs. Human MOS:** Evaluating TTS output by transcribing generated audio with an STT engine (such as Faster-Whisper) and computing WER/CER or numeric match measures **automated transcription intelligibility**, **not** human Mean Opinion Score (MOS), emotional warmth, prosody, or naturalness.
* **ASR Verifier Bias & Audio Checks:** Round-trip WER/CER inherits the biases and error modes of the chosen STT verifier model and language normalization rules, particularly on Hindi and code-mixed Hinglish utterances. Clipping and silence ratios detect basic signal saturation or dead air, but do not replace human listening tests.

---

## 3. Current Engineering Trade-Offs & Limitations

* **Single-Node Local Prototype vs. 100 TB Distributed Production:** The runnable local stack uses Docker Compose, PostgreSQL, Redis/Celery, and local/S3-compatible storage; the 10M records/day, 100 TB, and 1,000 concurrent request architecture in `docs/ARCHITECTURE.md` describes the target evolution path rather than a live 100 TB cluster.
* **DNS Rebinding & Localhost/Ollama Caveats:** Checking DNS at validation time reduces SSRF risk, though DNS rebinding or direct IP-based tunneling can still occur if HTTP clients do not pin or re-verify resolved addresses at connection time; similarly, when running a local Ollama instance on the host or another container, explicit endpoint configuration must balance SSRF blocking with intended local model reachability.
* **Sample Size & Load-Test Variance:** Small load-test sample counts (`< 30` requests) produce wider confidence intervals and higher `P95`/`P99` variance; results are flagged with a small-sample caveat and separate queueing, network, and inference latencies alongside `warm` vs. `cold` state.
