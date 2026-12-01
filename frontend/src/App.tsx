import React, { useEffect, useMemo, useState } from "react";

type ScreenKey =
  | "overview"
  | "acquisition"
  | "datasets"
  | "models"
  | "builder"
  | "comparison"
  | "drilldown"
  | "reporting";

type BenchmarkRunRecord = {
  id: string;
  name: string;
  modality: string;
  model_name: string;
  status: string;
  metrics?: Record<string, unknown>;
};

const API_BASE =
  (import.meta as unknown as { env?: Record<string, string> }).env?.VITE_API_BASE ||
  "http://localhost:8000";

const SCREENS: { key: ScreenKey; label: string }[] = [
  { key: "overview", label: "1. Research Overview" },
  { key: "acquisition", label: "2. Data Acquisition" },
  { key: "datasets", label: "3. Dataset Explorer" },
  { key: "models", label: "4. Model Registry" },
  { key: "builder", label: "5. Experiment Builder" },
  { key: "comparison", label: "6. Benchmark Comparison" },
  { key: "drilldown", label: "7. Experiment Drill-Down" },
  { key: "reporting", label: "8. Reporting & Export" },
];

const REGISTERED_MODELS = [
  { id: "llm-openai-compat", modality: "LLM", adapter: "OpenAICompatibleLLMAdapter", mode: "sync + streaming + tools" },
  { id: "llm-hf-local", modality: "LLM", adapter: "LocalTransformersLLMAdapter", mode: "local transformers" },
  { id: "stt-faster-whisper", modality: "STT", adapter: "FasterWhisperSTTAdapter", mode: "batch + chunked streaming" },
  { id: "stt-wave-fallback", modality: "STT", adapter: "WaveEnergyFallbackSTTAdapter", mode: "WAV timing fallback" },
  { id: "tts-gtts-wav", modality: "TTS", adapter: "GTTSTTSAdapter", mode: "gTTS -> ffmpeg 16kHz WAV" },
  { id: "tts-tone-cadence", modality: "TTS", adapter: "ToneCadenceTTSAdapter", mode: "local PCM WAV" },
];

function resolveMediaUrl(rawPathOrRel: string): string {
  const trimmed = rawPathOrRel.trim();
  if (!trimmed) return "";
  if (trimmed.startsWith("http://") || trimmed.startsWith("https://")) return trimmed;
  const idx = trimmed.indexOf("data/processed/");
  if (idx >= 0) {
    const rel = trimmed.slice(idx + "data/processed/".length).replace(/^\/+/, "");
    return `${API_BASE}/media/${rel}`;
  }
  return `${API_BASE}/media/${trimmed.replace(/^\/+/, "")}`;
}

export default function App() {
  const [activeScreen, setActiveScreen] = useState<ScreenKey>("overview");
  const [health, setHealth] = useState<Record<string, unknown> | null>(null);
  const [records, setRecords] = useState<Array<Record<string, unknown>>>([]);
  const [datasets, setDatasets] = useState<Array<Record<string, unknown>>>([]);
  const [previewData, setPreviewData] = useState<Record<string, unknown> | null>(null);
  const [benchmarks, setBenchmarks] = useState<BenchmarkRunRecord[]>([]);
  const [selectedRunId, setSelectedRunId] = useState<string>("");
  const [compareRunAId, setCompareRunAId] = useState<string>("");
  const [compareRunBId, setCompareRunBId] = useState<string>("");
  const [jobLookupId, setJobLookupId] = useState<string>("");
  const [jobDetail, setJobDetail] = useState<Record<string, unknown> | null>(null);
  const [failureReport, setFailureReport] = useState<Record<string, unknown> | null>(null);
  const [loadReport, setLoadReport] = useState<Record<string, unknown> | null>(null);
  const [statusMessage, setStatusMessage] = useState<string>("");
  const [errorMessage, setErrorMessage] = useState<string>("");

  const [scrapeUrl, setScrapeUrl] = useState<string>("https://example.com");
  const [sourceType, setSourceType] = useState<string>("static_html");
  const [dsName, setDsName] = useState<string>("multilingual_sample");
  const [dsVersion, setDsVersion] = useState<string>("v1");
  const [dsLocation, setDsLocation] = useState<string>("sample_data/multilingual_eval_sample.jsonl");
  const [dsSynthetic, setDsSynthetic] = useState<boolean>(false);
  const [benchModality, setBenchModality] = useState<"llm" | "stt" | "tts">("tts");
  const [benchModelName, setBenchModelName] = useState<string>("tone_cadence_v1");
  const [benchDatasetId, setBenchDatasetId] = useState<string>("");
  const [loadRequestsPerLevel, setLoadRequestsPerLevel] = useState<number>(15);
  const [audioRelPath, setAudioRelPath] = useState<string>("tts_audio/tone_cadence_v1_0.wav");

  async function apiFetch(path: string, init?: RequestInit) {
    setErrorMessage("");
    const res = await fetch(`${API_BASE}${path}`, {
      headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
      ...init,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.detail || `Request failed (${res.status})`);
    }
    return data;
  }

  async function refreshAll() {
    try {
      const [h, r, d, b] = await Promise.all([
        apiFetch("/health"),
        apiFetch("/records?limit=50"),
        apiFetch("/datasets"),
        apiFetch("/benchmarks"),
      ]);
      setHealth(h);
      setRecords(Array.isArray(r.records) ? r.records : []);
      const dsList = Array.isArray(d.datasets) ? d.datasets : [];
      setDatasets(dsList);
      if (dsList.length > 0 && !benchDatasetId) {
        setBenchDatasetId(String(dsList[0].id));
      }
      const runs: BenchmarkRunRecord[] = Array.isArray(b.runs) ? b.runs : [];
      setBenchmarks(runs);
      if (runs.length > 0) {
        if (!selectedRunId) setSelectedRunId(String(runs[0].id));
        if (!compareRunAId) setCompareRunAId(String(runs[0].id));
        if (!compareRunBId) setCompareRunBId(String(runs[1]?.id || runs[0].id));
      }
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : "Failed to load backend state.");
    }
  }

  useEffect(() => {
    refreshAll();
  }, []);

  const selectedRun = useMemo(
    () => benchmarks.find((r) => String(r.id) === selectedRunId) || benchmarks[0] || null,
    [benchmarks, selectedRunId]
  );

  const runA = useMemo(
    () => benchmarks.find((r) => String(r.id) === compareRunAId) || null,
    [benchmarks, compareRunAId]
  );
  const runB = useMemo(
    () => benchmarks.find((r) => String(r.id) === compareRunBId) || null,
    [benchmarks, compareRunBId]
  );

  async function handleSubmitScrapeJob(e: React.FormEvent) {
    e.preventDefault();
    try {
      const created = await apiFetch("/jobs", {
        method: "POST",
        body: JSON.stringify({
          job_type: "scrape",
          idempotency_key: `scrape-${Date.now()}`,
          payload: {
            targets: [{ url: scrapeUrl, source_type: sourceType, max_pages: 2 }],
            dataset_name: "scraped_corpus",
            dataset_version: "v1",
          },
        }),
      });
      setJobLookupId(String(created.job_id));
      setStatusMessage(`Queued scrape job ${created.job_id}`);
      await refreshAll();
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : "Failed to queue scrape job.");
    }
  }

  async function handleImportDataset(e: React.FormEvent) {
    e.preventDefault();
    try {
      const imported = await apiFetch("/datasets/import", {
        method: "POST",
        body: JSON.stringify({
          name: dsName,
          version: dsVersion,
          modality: "llm",
          source_type: "local_file",
          source_location: dsLocation,
          allowed_languages: ["en", "hi", "hinglish"],
          is_synthetic: dsSynthetic,
        }),
      });
      setStatusMessage(`Imported dataset ${imported.name}:${imported.version} (${imported.record_count} records)`);
      await refreshAll();
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : "Dataset import failed.");
    }
  }

  async function handlePreviewDataset(datasetId: string) {
    try {
      const prev = await apiFetch(`/datasets/${datasetId}/preview?limit=10`);
      setPreviewData(prev);
      setActiveScreen("datasets");
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : "Preview failed.");
    }
  }

  async function handleTriggerBenchmark(e: React.FormEvent) {
    e.preventDefault();
    try {
      const res = await apiFetch("/benchmarks/run", {
        method: "POST",
        body: JSON.stringify({
          run_name: `${benchModality}_${benchModelName}`,
          modality: benchModality,
          model_name: benchModelName,
          dataset_id: benchDatasetId || null,
          streaming: benchModality !== "tts",
        }),
      });
      setJobLookupId(String(res.job_id));
      setStatusMessage(`Queued ${benchModality.toUpperCase()} benchmark job ${res.job_id}`);
      await refreshAll();
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : "Benchmark job failed.");
    }
  }

  async function handleFetchJob(e: React.FormEvent) {
    e.preventDefault();
    if (!jobLookupId.trim()) return;
    try {
      const detail = await apiFetch(`/jobs/${jobLookupId.trim()}`);
      setJobDetail(detail);
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : "Job lookup failed.");
    }
  }

  async function handleCancelJob() {
    if (!jobLookupId.trim()) return;
    try {
      const res = await apiFetch(`/jobs/${jobLookupId.trim()}/cancel`, { method: "POST" });
      setStatusMessage(`Job ${res.job_id} status: ${res.status}`);
      await handleFetchJob({ preventDefault: () => {} } as React.FormEvent);
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : "Cancel failed.");
    }
  }

  async function handleRunFailures() {
    try {
      const res = await apiFetch("/failures/run-all", { method: "POST" });
      setFailureReport(res);
      setStatusMessage("Completed all 7 failure recovery scenario checks.");
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : "Failure test run failed.");
    }
  }

  async function handleRunLoadSuite() {
    try {
      const res = await apiFetch("/load-tests/run", {
        method: "POST",
        body: JSON.stringify({
          concurrency_levels: [1, 5, 10, 25],
          requests_per_level: loadRequestsPerLevel,
          streaming: false,
          enable_response_cache: true,
        }),
      });
      setLoadReport(res.report || res);
      setStatusMessage("Completed concurrency load test suite (1, 5, 10, 25).");
      await refreshAll();
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : "Load test failed.");
    }
  }

  function downloadExport(format: "json" | "csv") {
    const payloadObj = {
      exported_at: new Date().toISOString(),
      benchmarks,
      datasets,
      load_report: loadReport,
      failure_report: failureReport,
    };
    let content = "";
    let mime = "application/json";
    if (format === "json") {
      content = JSON.stringify(payloadObj, null, 2);
    } else {
      const header = ["id", "name", "modality", "model_name", "status"];
      const lines = [
        header.join(","),
        ...benchmarks.map((b) =>
          header.map((col) => JSON.stringify(String(b[col] ?? ""))).join(",")
        ),
      ];
      content = lines.join("\n");
      mime = "text/csv;charset=utf-8;";
    }
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `benchmark_report.${format}`;
    a.click();
    URL.revokeObjectURL(url);
  }

  async function copyShareableSummary() {
    const summaryText = [
      `ML Research & Benchmarking Platform Summary`,
      `Datasets: ${datasets.length} | Scraped Records: ${records.length} | Recorded Runs: ${benchmarks.length}`,
      selectedRun ? `Selected Run: ${selectedRun.name} (${selectedRun.modality} / ${selectedRun.model_name})` : "Selected Run: None",
    ].join("\n");
    try {
      await navigator.clipboard.writeText(summaryText);
      setStatusMessage("Copied shareable summary to clipboard.");
    } catch {
      setStatusMessage("Summary prepared in reporting view.");
    }
  }

  const audioUrl = resolveMediaUrl(audioRelPath);

  return (
    <div style={{ fontFamily: "system-ui, -apple-system, sans-serif", maxWidth: 1200, margin: "0 auto", padding: 20 }}>
      <header style={{ borderBottom: "1px solid #d1d5db", paddingBottom: 12, marginBottom: 16 }}>
        <h1 style={{ margin: 0, fontSize: 22 }}>ML Research &amp; Benchmarking Platform</h1>
        <div style={{ marginTop: 8, display: "flex", gap: 8, flexWrap: "wrap" }}>
          {SCREENS.map((s) => (
            <button
              key={s.key}
              onClick={() => setActiveScreen(s.key)}
              style={{
                padding: "6px 10px",
                cursor: "pointer",
                fontWeight: activeScreen === s.key ? 700 : 400,
                background: activeScreen === s.key ? "#111827" : "#f3f4f6",
                color: activeScreen === s.key ? "#ffffff" : "#111827",
                border: "1px solid #d1d5db",
                borderRadius: 6,
              }}
            >
              {s.label}
            </button>
          ))}
          <button onClick={refreshAll} style={{ padding: "6px 10px", cursor: "pointer", marginLeft: "auto" }}>
            Refresh Live State
          </button>
        </div>
      </header>

      {statusMessage && (
        <div style={{ background: "#ecfdf5", border: "1px solid #10b981", padding: 10, borderRadius: 6, marginBottom: 12 }}>
          {statusMessage}
        </div>
      )}
      {errorMessage && (
        <div style={{ background: "#fef2f2", border: "1px solid #ef4444", padding: 10, borderRadius: 6, marginBottom: 12 }}>
          {errorMessage}
        </div>
      )}

      {activeScreen === "overview" && (
        <section>
          <h2>1. Research Overview</h2>
          <p>Live counts from PostgreSQL/FastAPI (zero hardcoded benchmark scores):</p>
          <ul>
            <li><strong>API Health:</strong> {health ? String(health.status) : "Checking..."}</li>
            <li><strong>Scraped Records:</strong> {records.length}</li>
            <li><strong>Versioned Datasets:</strong> {datasets.length}</li>
            <li><strong>Recorded Benchmark / Load Runs:</strong> {benchmarks.length}</li>
          </ul>
        </section>
      )}

      {activeScreen === "acquisition" && (
        <section>
          <h2>2. Data Acquisition</h2>
          <form onSubmit={handleSubmitScrapeJob} style={{ display: "flex", gap: 8, flexWrap: "wrap", marginBottom: 16 }}>
            <input
              type="text"
              value={scrapeUrl}
              onChange={(e) => setScrapeUrl(e.target.value)}
              placeholder="Target URL"
              style={{ padding: 6, minWidth: 280 }}
            />
            <select value={sourceType} onChange={(e) => setSourceType(e.target.value)} style={{ padding: 6 }}>
              <option value="static_html">static_html</option>
              <option value="browser_js">browser_js</option>
              <option value="api_dataset">api_dataset</option>
            </select>
            <button type="submit" style={{ padding: "6px 12px", cursor: "pointer" }}>Queue Scrape Job</button>
          </form>
          <h3>Recent Scraped Records ({records.length})</h3>
          <pre style={{ background: "#f9fafb", padding: 12, borderRadius: 6, maxHeight: 320, overflow: "auto" }}>
            {JSON.stringify(records.slice(0, 15), null, 2)}
          </pre>
        </section>
      )}

      {activeScreen === "datasets" && (
        <section>
          <h2>3. Dataset Explorer &amp; Lineage</h2>
          <form onSubmit={handleImportDataset} style={{ display: "flex", gap: 8, flexWrap: "wrap", marginBottom: 16 }}>
            <input value={dsName} onChange={(e) => setDsName(e.target.value)} placeholder="Dataset name" style={{ padding: 6 }} />
            <input value={dsVersion} onChange={(e) => setDsVersion(e.target.value)} placeholder="Version" style={{ padding: 6, width: 90 }} />
            <input value={dsLocation} onChange={(e) => setDsLocation(e.target.value)} placeholder="Path or URL" style={{ padding: 6, minWidth: 260 }} />
            <label style={{ display: "flex", alignItems: "center", gap: 4 }}>
              <input type="checkbox" checked={dsSynthetic} onChange={(e) => setDsSynthetic(e.target.checked)} />
              Synthetic
            </label>
            <button type="submit" style={{ padding: "6px 12px", cursor: "pointer" }}>Import &amp; Version</button>
          </form>

          <h3>Versioned Datasets ({datasets.length})</h3>
          {datasets.map((d) => (
            <div key={String(d.id)} style={{ border: "1px solid #e5e7eb", padding: 10, borderRadius: 6, marginBottom: 8 }}>
              <strong>{String(d.name)}:{String(d.version)}</strong> ({String(d.modality)}) — {String(d.record_count)} records —{" "}
              <span>{d.is_synthetic ? "Synthetic" : "Original"}</span>{" "}
              <button onClick={() => handlePreviewDataset(String(d.id))} style={{ marginLeft: 8, cursor: "pointer" }}>
                Preview &amp; Lineage
              </button>
              <a
                href={`${API_BASE}/datasets/${String(d.id)}/export?fmt=jsonl`}
                style={{ marginLeft: 8 }}
              >
                Export JSONL
              </a>
              <a
                href={`${API_BASE}/datasets/${String(d.id)}/export?fmt=csv`}
                style={{ marginLeft: 8 }}
              >
                Export CSV
              </a>
            </div>
          ))}

          {previewData && (
            <pre style={{ background: "#f9fafb", padding: 12, borderRadius: 6, maxHeight: 320, overflow: "auto" }}>
              {JSON.stringify(previewData, null, 2)}
            </pre>
          )}
        </section>
      )}

      {activeScreen === "models" && (
        <section>
          <h2>4. Model Registry (LLM, STT, TTS)</h2>
          <table border={1} cellPadding={8} style={{ borderCollapse: "collapse", width: "100%" }}>
            <thead>
              <tr>
                <th>ID</th>
                <th>Modality</th>
                <th>Adapter Class</th>
                <th>Capabilities</th>
              </tr>
            </thead>
            <tbody>
              {REGISTERED_MODELS.map((m) => (
                <tr key={m.id}>
                  <td>{m.id}</td>
                  <td>{m.modality}</td>
                  <td>{m.adapter}</td>
                  <td>{m.mode}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}

      {activeScreen === "builder" && (
        <section>
          <h2>5. Experiment Builder, Failure Scenarios &amp; Load Suite</h2>
          <form onSubmit={handleTriggerBenchmark} style={{ display: "flex", gap: 8, flexWrap: "wrap", marginBottom: 16 }}>
            <select
              value={benchModality}
              onChange={(e) => setBenchModality(e.target.value as "llm" | "stt" | "tts")}
              style={{ padding: 6 }}
            >
              <option value="llm">llm</option>
              <option value="stt">stt</option>
              <option value="tts">tts</option>
            </select>
            <input
              value={benchModelName}
              onChange={(e) => setBenchModelName(e.target.value)}
              placeholder="Model name"
              style={{ padding: 6 }}
            />
            <select
              value={benchDatasetId}
              onChange={(e) => setBenchDatasetId(e.target.value)}
              style={{ padding: 6, minWidth: 200 }}
            >
              <option value="">Default prompts</option>
              {datasets.map((d) => (
                <option key={String(d.id)} value={String(d.id)}>
                  {String(d.name)}:{String(d.version)}
                </option>
              ))}
            </select>
            <button type="submit" style={{ padding: "6px 12px", cursor: "pointer" }}>
              Run Modality Benchmark
            </button>
          </form>

          <div style={{ display: "flex", gap: 12, flexWrap: "wrap", marginBottom: 16 }}>
            <button onClick={handleRunFailures} style={{ padding: "8px 14px", cursor: "pointer" }}>
              Run All 7 Failure Scenarios
            </button>
            <label style={{ display: "flex", alignItems: "center", gap: 6 }}>
              Requests / Level:
              <input
                type="number"
                min={1}
                max={200}
                value={loadRequestsPerLevel}
                onChange={(e) => setLoadRequestsPerLevel(Number(e.target.value))}
                style={{ width: 70, padding: 6 }}
              />
            </label>
            <button onClick={handleRunLoadSuite} style={{ padding: "8px 14px", cursor: "pointer" }}>
              Run Load Suite (Concurrency 1, 5, 10, 25)
            </button>
          </div>

          <form onSubmit={handleFetchJob} style={{ display: "flex", gap: 8, marginBottom: 16 }}>
            <input
              value={jobLookupId}
              onChange={(e) => setJobLookupId(e.target.value)}
              placeholder="Job ID to inspect or cancel"
              style={{ padding: 6, minWidth: 280 }}
            />
            <button type="submit" style={{ padding: "6px 12px", cursor: "pointer" }}>Inspect Job</button>
            <button type="button" onClick={handleCancelJob} style={{ padding: "6px 12px", cursor: "pointer" }}>
              Cancel Job
            </button>
          </form>

          {failureReport && (
            <>
              <h3>7-Scenario Failure Recovery Report</h3>
              <pre style={{ background: "#f9fafb", padding: 12, borderRadius: 6, maxHeight: 280, overflow: "auto" }}>
                {JSON.stringify(failureReport, null, 2)}
              </pre>
            </>
          )}

          {loadReport && (
            <>
              <h3>Concurrency Load Suite Report (1, 5, 10, 25)</h3>
              <pre style={{ background: "#f9fafb", padding: 12, borderRadius: 6, maxHeight: 320, overflow: "auto" }}>
                {JSON.stringify(loadReport, null, 2)}
              </pre>
            </>
          )}
        </section>
      )}

      {activeScreen === "comparison" && (
        <section>
          <h2>6. Benchmark Comparison</h2>
          {benchmarks.length === 0 ? (
            <p>No benchmark or load runs recorded yet. Run a benchmark or load test first.</p>
          ) : (
            <>
              <div style={{ display: "flex", gap: 12, flexWrap: "wrap", marginBottom: 12 }}>
                <label>
                  Run A:{" "}
                  <select value={compareRunAId} onChange={(e) => setCompareRunAId(e.target.value)} style={{ padding: 6 }}>
                    {benchmarks.map((b) => (
                      <option key={b.id} value={b.id}>{b.name} ({b.id.slice(0, 8)})</option>
                    ))}
                  </select>
                </label>
                <label>
                  Run B:{" "}
                  <select value={compareRunBId} onChange={(e) => setCompareRunBId(e.target.value)} style={{ padding: 6 }}>
                    {benchmarks.map((b) => (
                      <option key={b.id} value={b.id}>{b.name} ({b.id.slice(0, 8)})</option>
                    ))}
                  </select>
                </label>
              </div>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
                <pre style={{ background: "#f9fafb", padding: 12, borderRadius: 6, maxHeight: 320, overflow: "auto" }}>
                  {JSON.stringify(runA, null, 2)}
                </pre>
                <pre style={{ background: "#f9fafb", padding: 12, borderRadius: 6, maxHeight: 320, overflow: "auto" }}>
                  {JSON.stringify(runB, null, 2)}
                </pre>
              </div>
            </>
          )}
        </section>
      )}

      {activeScreen === "drilldown" && (
        <section>
          <h2>7. Experiment Drill-Down &amp; Audio Playback</h2>
          <div style={{ marginBottom: 12 }}>
            <label style={{ marginRight: 8 }}>Select Benchmark Run:</label>
            <select value={selectedRunId} onChange={(e) => setSelectedRunId(e.target.value)} style={{ padding: 6 }}>
              {benchmarks.map((b) => (
                <option key={b.id} value={b.id}>
                  {b.name} — {b.model_name} ({b.id.slice(0, 8)})
                </option>
              ))}
            </select>
          </div>

          <div style={{ marginBottom: 12, display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
            <input
              value={audioRelPath}
              onChange={(e) => setAudioRelPath(e.target.value)}
              placeholder="Relative path under data/processed, e.g. tts_audio/tone_cadence_v1_0.wav"
              style={{ padding: 6, minWidth: 360 }}
            />
            {audioUrl && <audio controls src={audioUrl} />}
          </div>

          {jobDetail && (
            <>
              <h3>Job Detail</h3>
              <pre style={{ background: "#f9fafb", padding: 12, borderRadius: 6, maxHeight: 220, overflow: "auto" }}>
                {JSON.stringify(jobDetail, null, 2)}
              </pre>
            </>
          )}

          <h3>Selected Run Telemetry</h3>
          <pre style={{ background: "#f9fafb", padding: 12, borderRadius: 6, maxHeight: 360, overflow: "auto" }}>
            {JSON.stringify(selectedRun, null, 2)}
          </pre>
        </section>
      )}

      {activeScreen === "reporting" && (
        <section>
          <h2>8. Reporting &amp; Export</h2>
          <p>Export real measured runs and dataset metadata as JSON or CSV:</p>
          <div style={{ display: "flex", gap: 10 }}>
            <button onClick={() => downloadExport("json")} style={{ padding: "8px 14px", cursor: "pointer" }}>
              Download JSON Report
            </button>
            <button onClick={() => downloadExport("csv")} style={{ padding: "8px 14px", cursor: "pointer" }}>
              Download CSV Summary
            </button>
            <button onClick={copyShareableSummary} style={{ padding: "8px 14px", cursor: "pointer" }}>
              Copy Shareable Summary
            </button>
          </div>
        </section>
      )}
    </div>
  );
}
