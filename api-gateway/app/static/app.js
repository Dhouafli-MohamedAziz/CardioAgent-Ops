const form = document.getElementById("pcg-form");
const wavInput = document.getElementById("wav-input");
const dropzone = document.getElementById("dropzone");
const fileLabel = document.getElementById("file-label");
const audioPreview = document.getElementById("audio-preview");
const analyzeBtn = document.getElementById("analyze-btn");
const streamBtn = document.getElementById("stream-btn");
const genUuidBtn = document.getElementById("gen-uuid-btn");
const sessionInput = document.getElementById("session-input");
const errorBox = document.getElementById("error-box");
const stageBar = document.getElementById("stage-bar");
const resultsSection = document.getElementById("results-section");

async function checkHealth() {
  const badge = document.getElementById("health-badge");
  try {
    const resp = await fetch("/health");
    if (!resp.ok) throw new Error("Unhealthy");
    const data = await resp.json();
    badge.textContent = `Gateway Online (v${data.version})`;
    badge.className = "badge badge-ok";
  } catch {
    badge.textContent = "Gateway Offline";
    badge.className = "badge badge-danger";
  }
}

function setSelectedFile(file) {
  if (!file) return;
  fileLabel.textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
  audioPreview.src = URL.createObjectURL(file);
  audioPreview.classList.remove("hidden");
}

wavInput.addEventListener("change", () => setSelectedFile(wavInput.files[0]));

dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});

dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));

dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer.files.length > 0) {
    wavInput.files = e.dataTransfer.files;
    setSelectedFile(e.dataTransfer.files[0]);
  }
});

genUuidBtn.addEventListener("click", () => {
  sessionInput.value = crypto.randomUUID();
});

function buildFormData() {
  const file = wavInput.files[0];
  if (!file) {
    throw new Error("Please select a .wav file first.");
  }
  const fd = new FormData();
  fd.append("file", file);
  const promptVal = document.getElementById("prompt-input").value.trim();
  const sessionVal = sessionInput.value.trim();
  const hashVal = document.getElementById("hash-input").value.trim();
  if (promptVal) fd.append("prompt", promptVal);
  if (sessionVal) fd.append("session_id", sessionVal);
  if (hashVal) fd.append("anonymized_patient_hash", hashVal);
  return fd;
}

function buildHeaders() {
  const headers = {};
  const apiKey = document.getElementById("api-key-input").value.trim();
  if (apiKey) headers["X-API-Key"] = apiKey;
  return headers;
}

function showError(msg) {
  errorBox.textContent = msg;
  errorBox.classList.remove("hidden");
}

function clearUI() {
  errorBox.classList.add("hidden");
  resultsSection.classList.add("hidden");
  document.querySelectorAll(".stage").forEach((el) => {
    el.classList.remove("active", "done");
  });
}

function setBusy(busy) {
  analyzeBtn.disabled = busy;
  streamBtn.disabled = busy;
}

function renderResults(data) {
  const audio = data.audio_analysis;
  const assess = data.clinical_assessment;
  const pct = (audio.probability_pathological * 100).toFixed(1);

  const labelPill = document.getElementById("label-pill");
  labelPill.textContent = audio.label;
  labelPill.className = `badge ${audio.label === "pathological" ? "badge-danger" : "badge-ok"}`;

  document.getElementById("prob-value").textContent = `${pct}%`;
  document.getElementById("duration-value").textContent = `${audio.duration_s.toFixed(2)}s`;
  document.getElementById("windows-value").textContent = String(audio.n_windows);

  const probBar = document.getElementById("prob-bar");
  probBar.style.width = `${pct}%`;
  probBar.style.background = audio.label === "pathological" ? "var(--danger)" : "var(--ok)";

  const winBars = document.getElementById("window-bars");
  winBars.innerHTML = "";
  audio.window_probabilities.forEach((p, idx) => {
    const bar = document.createElement("div");
    bar.className = "win-bar";
    bar.style.height = `${Math.max(8, Math.round(p * 100))}%`;
    bar.style.background = p >= audio.threshold ? "var(--danger)" : "var(--ok)";
    bar.title = `Window ${idx + 1}: ${(p * 100).toFixed(1)}%`;
    winBars.appendChild(bar);
  });

  const sq = audio.signal_quality;
  document.getElementById("signal-meta").textContent =
    `Signal Quality: RMS=${sq.rms.toFixed(4)} | Clipped=${(sq.clipped_ratio * 100).toFixed(2)}% | Silent=${sq.is_silent}`;
  document.getElementById("model-meta").textContent =
    `Model: ${audio.model.name} v${audio.model.version} | SHA-256: ${audio.model.sha256.slice(0, 16)}...`;

  const urgencyPill = document.getElementById("urgency-pill");
  urgencyPill.textContent = `Urgency: ${assess.urgency}`;
  const urgClass =
    assess.urgency === "high" || assess.urgency === "critical"
      ? "badge-danger"
      : assess.urgency === "moderate"
        ? "badge-warn"
        : "badge-ok";
  urgencyPill.className = `badge ${urgClass}`;

  document.getElementById("assessment-summary").textContent = assess.summary;

  const actionsList = document.getElementById("actions-list");
  actionsList.innerHTML = "";
  assess.recommended_actions.forEach((act) => {
    const li = document.createElement("li");
    li.textContent = act;
    actionsList.appendChild(li);
  });

  const t = data.telemetry;
  document.getElementById("telemetry-line").textContent =
    `Audio: ${t.audio_engine_latency_ms}ms • RAG: ${t.vector_db_latency_ms}ms • LLM: ${t.llm_server_latency_ms}ms • Total: ${t.total_latency_ms}ms`;

  const evList = document.getElementById("evidence-list");
  evList.innerHTML = "";
  if (data.clinical_evidence.length === 0) {
    evList.textContent = "No matching clinical guidelines retrieved.";
  } else {
    data.clinical_evidence.forEach((ev) => {
      const div = document.createElement("div");
      div.className = "evidence-item";

      const header = document.createElement("div");
      header.className = "evidence-header";

      const title = document.createElement("span");
      title.textContent = `${ev.source} (${ev.id})`;
      header.appendChild(title);

      const score = document.createElement("span");
      score.textContent = `Score: ${ev.score.toFixed(3)}`;
      header.appendChild(score);

      const excerpt = document.createElement("p");
      excerpt.className = "evidence-excerpt";
      excerpt.textContent = ev.excerpt;

      div.appendChild(header);
      div.appendChild(excerpt);
      evList.appendChild(div);
    });
  }

  resultsSection.classList.remove("hidden");
}

async function parseErrorResponse(resp) {
  try {
    const errJson = await resp.json();
    if (errJson.error) {
      return `${errJson.error.code}: ${errJson.error.message}`;
    }
  } catch {
    // ignore JSON parse failure
  }
  return `Request failed with HTTP ${resp.status}`;
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  clearUI();
  stageBar.classList.add("hidden");
  setBusy(true);
  try {
    const resp = await fetch("/analyze_pcg", {
      method: "POST",
      headers: buildHeaders(),
      body: buildFormData(),
    });
    if (!resp.ok) {
      showError(await parseErrorResponse(resp));
      return;
    }
    renderResults(await resp.json());
  } catch (err) {
    showError(err.message);
  } finally {
    setBusy(false);
  }
});

streamBtn.addEventListener("click", async () => {
  clearUI();
  stageBar.classList.remove("hidden");
  setBusy(true);
  try {
    const resp = await fetch("/analyze_pcg/stream", {
      method: "POST",
      headers: buildHeaders(),
      body: buildFormData(),
    });
    if (!resp.ok) {
      showError(await parseErrorResponse(resp));
      return;
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const events = buffer.split("\n\n");
      buffer = events.pop() || "";

      for (const rawEvent of events) {
        let eventName = "message";
        let dataLine = "";
        for (const line of rawEvent.split("\n")) {
          if (line.startsWith("event:")) eventName = line.slice(6).trim();
          if (line.startsWith("data:")) dataLine += line.slice(5).trim();
        }
        if (!dataLine) continue;
        if (eventName === "completed") {
          renderResults(JSON.parse(dataLine));
        } else {
          const el = document.querySelector(`.stage[data-stage="${eventName}"]`);
          if (el) el.classList.add("done");
        }
      }
    }
  } catch (err) {
    showError(err.message);
  } finally {
    setBusy(false);
  }
});

checkHealth();
