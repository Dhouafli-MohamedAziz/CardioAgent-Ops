const wavInput = document.getElementById("wav-input");
const dropzone = document.getElementById("dropzone");
const fileLabel = document.getElementById("file-label");
const audioPreview = document.getElementById("audio-preview");
const recordingPreview = document.getElementById("recording-preview");
const waveform = document.getElementById("waveform");
const analyzeBtn = document.getElementById("analyze-btn");
const streamBtn = document.getElementById("stream-btn");
const askBtn = document.getElementById("ask-btn");
const followUpForm = document.getElementById("follow-up-form");
const questionInput = document.getElementById("question-input");
const conversation = document.getElementById("conversation");
const errorBox = document.getElementById("error-box");
const stageBar = document.getElementById("stage-bar");
const resultsSection = document.getElementById("results-section");
const reportLoading = document.getElementById("report-loading");
const reportEmpty = document.getElementById("report-empty");
const reportError = document.getElementById("report-error");
const reportContent = document.getElementById("report-content");
const reportSelect = document.getElementById("report-select");

const modelNames = {
  decision_tree: "Decision tree",
  svm_rbf: "RBF support-vector machine",
  custom_cnn: "Custom CNN",
  resnet18_transfer: "ResNet-18 transfer",
  transformer_cnn_hybrid: "CNN–Transformer hybrid",
};

const chartDescriptions = {
  model_comparison: {
    title: "Model comparison",
    alt: "Recording-level validation metrics compared across all benchmark models.",
  },
  validation_curves: {
    title: "Precision–recall and ROC curves",
    alt: "Validation precision–recall and ROC curves for each model.",
  },
  threshold_tradeoff: {
    title: "Threshold trade-off",
    alt: "Validation precision, recall, F1, and specificity across decision thresholds.",
  },
  loss_curves: {
    title: "Learning curves",
    alt: "Training and validation loss across neural model training epochs.",
  },
  held_out_confusion_matrix: {
    title: "Held-out test confusion matrix",
    alt: "Counts of held-out test recordings by reference label and model prediction.",
  },
};

let audioObjectUrl = "";
let reportIndex = [];

async function checkHealth() {
  const badge = document.getElementById("health-badge");
  const light = document.querySelector(".status-light");
  try {
    const response = await fetch("/health");
    if (!response.ok) throw new Error("Gateway health check failed");
    await response.json();
    badge.textContent = "Gateway online";
    light.classList.add("is-online");
  } catch {
    badge.textContent = "Gateway offline";
    light.classList.remove("is-online");
  }
}

function showError(message) {
  errorBox.textContent = message;
  errorBox.classList.remove("hidden");
}

function clearAnalysis() {
  errorBox.classList.add("hidden");
  resultsSection.classList.add("hidden");
  stageBar.classList.add("hidden");
  conversation.replaceChildren();
  document.querySelectorAll(".stage").forEach((stage) => {
    stage.classList.remove("is-active", "is-done");
  });
}

function setBusy(busy) {
  analyzeBtn.disabled = busy;
  streamBtn.disabled = busy;
  askBtn.disabled = busy;
  analyzeBtn.textContent = busy ? "Analyzing…" : "Analyze recording";
}

function drawWaveform(samples) {
  const namespace = "http://www.w3.org/2000/svg";
  const baseline = document.createElementNS(namespace, "line");
  baseline.setAttribute("x1", "0");
  baseline.setAttribute("x2", "1000");
  baseline.setAttribute("y1", "70");
  baseline.setAttribute("y2", "70");
  baseline.setAttribute("class", "wave-baseline");

  const path = document.createElementNS(namespace, "path");
  const bucketCount = Math.min(800, Math.max(120, Math.floor(samples.length / 180)));
  const step = Math.max(1, Math.floor(samples.length / bucketCount));
  const segments = [];
  for (let bucket = 0; bucket < bucketCount; bucket += 1) {
    const start = bucket * step;
    const end = Math.min(samples.length, start + step);
    let low = 1;
    let high = -1;
    for (let index = start; index < end; index += 1) {
      const sample = Number.isFinite(samples[index]) ? samples[index] : 0;
      low = Math.min(low, sample);
      high = Math.max(high, sample);
    }
    const x = (bucket / Math.max(bucketCount - 1, 1)) * 1000;
    const top = 70 - Math.max(-1, Math.min(1, high)) * 58;
    const bottom = 70 - Math.max(-1, Math.min(1, low)) * 58;
    segments.push(`M${x.toFixed(2)} ${top.toFixed(2)}V${bottom.toFixed(2)}`);
  }
  path.setAttribute("d", segments.join(""));
  path.setAttribute("class", "wave-trace");
  waveform.replaceChildren(baseline, path);
}

async function previewWaveform(file) {
  const AudioContextClass = window.AudioContext || window.webkitAudioContext;
  if (!AudioContextClass) {
    document.getElementById("recording-state").textContent =
      "Audio preview ready; waveform display is unavailable in this browser.";
    return;
  }

  const context = new AudioContextClass();
  try {
    const decoded = await context.decodeAudioData(await file.arrayBuffer());
    drawWaveform(decoded.getChannelData(0));
    const duration = Number.isFinite(decoded.duration) ? decoded.duration : 0;
    document.getElementById("recording-duration").textContent =
      `${duration.toFixed(1)} seconds`;
    document.getElementById("waveform-end").textContent =
      `${duration.toFixed(1)} seconds`;
    document.getElementById("recording-state").textContent = "Ready to analyze";
  } catch {
    document.getElementById("recording-state").textContent =
      "Audio preview ready; the waveform could not be decoded.";
  } finally {
    await context.close();
  }
}

async function setSelectedFile(file) {
  if (!file) return;
  if (!file.name.toLowerCase().endsWith(".wav")) {
    wavInput.value = "";
    showError("Choose a WAV audio file to continue.");
    return;
  }

  clearAnalysis();
  errorBox.classList.add("hidden");
  if (audioObjectUrl) URL.revokeObjectURL(audioObjectUrl);
  audioObjectUrl = URL.createObjectURL(file);
  audioPreview.src = audioObjectUrl;
  fileLabel.textContent = "Recording loaded";
  document.getElementById("recording-duration").textContent = "Reading audio…";
  document.getElementById("recording-state").textContent = "Preparing local preview";
  recordingPreview.classList.remove("hidden");
  await previewWaveform(file);
}

wavInput.addEventListener("change", () => setSelectedFile(wavInput.files[0]));

dropzone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropzone.classList.add("is-dragging");
});

dropzone.addEventListener("dragleave", () => dropzone.classList.remove("is-dragging"));

dropzone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropzone.classList.remove("is-dragging");
  if (!event.dataTransfer.files.length) return;
  wavInput.files = event.dataTransfer.files;
  setSelectedFile(wavInput.files[0]);
});

document.getElementById("gen-uuid-btn").addEventListener("click", () => {
  document.getElementById("session-input").value = crypto.randomUUID();
});

function buildFormData(question = "") {
  const file = wavInput.files[0];
  if (!file) throw new Error("Choose a WAV recording before starting an analysis.");

  const formData = new FormData();
  formData.append("file", file);
  const context = document.getElementById("prompt-input").value.trim();
  const sessionId = document.getElementById("session-input").value.trim();
  const patientHash = document.getElementById("hash-input").value.trim();
  if (context) formData.append("prompt", context);
  if (question.trim()) formData.append("question", question.trim());
  if (sessionId) formData.append("session_id", sessionId);
  if (patientHash) formData.append("anonymized_patient_hash", patientHash);
  return formData;
}

function buildHeaders() {
  const apiKey = document.getElementById("api-key-input").value.trim();
  return apiKey ? { "X-API-Key": apiKey } : {};
}

async function parseErrorResponse(response) {
  try {
    const body = await response.json();
    if (body.error) return `${body.error.code}: ${body.error.message}`;
  } catch {
    return `Request failed with HTTP ${response.status}.`;
  }
  return `Request failed with HTTP ${response.status}.`;
}

function setBadge(element, label, tone) {
  element.textContent = label;
  element.className = `classification-pill ${tone}`;
}

function renderWindowScores(probabilities, threshold) {
  const list = document.getElementById("window-bars");
  list.replaceChildren();
  probabilities.forEach((probability, index) => {
    const score = Math.max(0, Math.min(1, Number(probability)));
    const flagged = score >= threshold;
    const row = document.createElement("div");
    row.className = `window-row ${flagged ? "is-flagged" : ""}`;
    row.setAttribute("role", "listitem");

    const label = document.createElement("span");
    label.className = "window-index";
    label.textContent = String(index + 1).padStart(2, "0");

    const track = document.createElement("span");
    track.className = "window-track";
    const fill = document.createElement("span");
    fill.className = "window-fill";
    fill.style.width = `${(score * 100).toFixed(1)}%`;
    track.appendChild(fill);

    const value = document.createElement("strong");
    value.className = "window-value";
    value.textContent = `${(score * 100).toFixed(1)}%`;
    const description = document.createElement("span");
    description.className = "visually-hidden";
    description.textContent = `Window ${index + 1}: ${
      flagged ? "at or above" : "below"
    } the configured threshold.`;
    row.append(label, track, value, description);
    list.appendChild(row);
  });
}

function renderResults(data) {
  const audio = data.audio_analysis;
  const assessment = data.clinical_assessment;
  const probability = Math.max(0, Math.min(1, audio.probability_pathological));
  const threshold = Math.max(0, Math.min(1, audio.threshold));
  const isFlagged = audio.label === "pathological";

  setBadge(
    document.getElementById("label-pill"),
    `Model label · ${audio.label}`,
    isFlagged ? "tone-alert" : "tone-calm",
  );
  document.getElementById("prob-value").textContent =
    `${(probability * 100).toFixed(1)}%`;
  document.getElementById("duration-value").textContent =
    `${audio.duration_s.toFixed(1)} seconds`;
  document.getElementById("windows-value").textContent = String(audio.n_windows);
  document.getElementById("prob-bar").style.width = `${probability * 100}%`;
  document.getElementById("prob-bar").classList.toggle("is-flagged", isFlagged);
  document.getElementById("threshold-mark").style.left = `${threshold * 100}%`;
  document.getElementById("threshold-label").textContent =
    `Threshold ${(threshold * 100).toFixed(0)}%`;
  renderWindowScores(audio.window_probabilities, threshold);

  const quality = audio.signal_quality;
  document.getElementById("quality-rms").textContent = quality.rms.toFixed(4);
  document.getElementById("quality-clipping").textContent =
    `${(quality.clipped_ratio * 100).toFixed(2)}%`;
  document.getElementById("quality-silence").textContent =
    quality.is_silent ? "Review" : "Passed";
  document.getElementById("signal-meta").textContent =
    `Signal quality check: RMS ${quality.rms.toFixed(4)}, clipped samples ${(quality.clipped_ratio * 100).toFixed(2)}%, silent ${quality.is_silent ? "yes" : "no"}.`;
  document.getElementById("model-meta").textContent =
    `Model ${audio.model.name} · version ${audio.model.version} · checksum ${audio.model.sha256.slice(0, 16)}…`;

  const urgency = assessment.urgency;
  const urgencyTone =
    urgency === "high" || urgency === "critical"
      ? "tone-alert"
      : urgency === "moderate"
        ? "tone-caution"
        : "tone-calm";
  setBadge(
    document.getElementById("urgency-pill"),
    `Summary priority · ${urgency}`,
    urgencyTone,
  );
  document.getElementById("assessment-summary").textContent = assessment.summary;

  const actionsList = document.getElementById("actions-list");
  actionsList.replaceChildren();
  assessment.recommended_actions.forEach((action) => {
    const item = document.createElement("li");
    item.textContent = action;
    actionsList.appendChild(item);
  });

  const telemetry = data.telemetry;
  document.getElementById("telemetry-line").textContent =
    `Audio engine ${telemetry.audio_engine_latency_ms} ms · Guidance search ${telemetry.vector_db_latency_ms} ms · Summary ${telemetry.llm_server_latency_ms} ms · Total ${telemetry.total_latency_ms} ms.`;

  const evidenceList = document.getElementById("evidence-list");
  evidenceList.replaceChildren();
  if (!data.clinical_evidence.length) {
    const empty = document.createElement("p");
    empty.className = "empty-evidence";
    empty.textContent = "No matching guideline excerpts were returned for this recording.";
    evidenceList.appendChild(empty);
  } else {
    data.clinical_evidence.forEach((evidence) => {
      const card = document.createElement("article");
      card.className = "evidence-item";
      const heading = document.createElement("h4");
      heading.textContent = evidence.source;
      const excerpt = document.createElement("p");
      excerpt.textContent = evidence.excerpt;
      const match = document.createElement("span");
      match.className = "evidence-match";
      match.textContent = `Retrieval match ${(evidence.score * 100).toFixed(0)}% · not a measure of clinical accuracy`;
      card.append(heading, excerpt, match);
      evidenceList.appendChild(card);
    });
  }

  resultsSection.classList.remove("hidden");
}

function appendConversationMessage(role, text) {
  const message = document.createElement("article");
  message.className = `conversation-message conversation-${role}`;
  const label = document.createElement("strong");
  label.textContent = role === "user" ? "You" : "CardioAgent";
  const content = document.createElement("p");
  content.textContent = text;
  message.append(label, content);
  conversation.appendChild(message);
  return message;
}

analyzeBtn.addEventListener("click", async () => {
  clearAnalysis();
  setBusy(true);
  try {
    const response = await fetch("/analyze_pcg", {
      method: "POST",
      headers: buildHeaders(),
      body: buildFormData(),
    });
    if (!response.ok) {
      showError(await parseErrorResponse(response));
      return;
    }
    renderResults(await response.json());
  } catch (error) {
    showError(error instanceof Error ? error.message : "The analysis request failed.");
  } finally {
    setBusy(false);
  }
});

streamBtn.addEventListener("click", async () => {
  clearAnalysis();
  stageBar.classList.remove("hidden");
  setBusy(true);
  try {
    const response = await fetch("/analyze_pcg/stream", {
      method: "POST",
      headers: buildHeaders(),
      body: buildFormData(),
    });
    if (!response.ok) {
      showError(await parseErrorResponse(response));
      return;
    }
    if (!response.body) throw new Error("The progress stream is unavailable.");

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    const stageNames = {
      audio_agent: "audio_agent",
      knowledge_rag_agent: "knowledge_rag_agent",
      reasoning_llm_agent: "reasoning_llm_agent",
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const events = buffer.split("\n\n");
      buffer = events.pop() || "";
      for (const rawEvent of events) {
        let eventName = "message";
        let eventData = "";
        for (const line of rawEvent.split("\n")) {
          if (line.startsWith("event:")) eventName = line.slice(6).trim();
          if (line.startsWith("data:")) eventData += line.slice(5).trim();
        }
        if (eventName === "completed" && eventData) {
          renderResults(JSON.parse(eventData));
          continue;
        }
        const stageName = stageNames[eventName];
        if (!stageName) continue;
        const current = document.querySelector(`[data-stage="${stageName}"]`);
        if (current) {
          current.classList.add("is-done");
          current.classList.remove("is-active");
          const next = current.nextElementSibling;
          if (next?.classList.contains("stage")) next.classList.add("is-active");
        }
      }
    }
  } catch (error) {
    showError(error instanceof Error ? error.message : "The progress stream failed.");
  } finally {
    setBusy(false);
  }
});

followUpForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = questionInput.value.trim();
  if (!question) return;

  errorBox.classList.add("hidden");
  const userMessage = appendConversationMessage("user", question);
  setBusy(true);
  askBtn.textContent = "Preparing answer…";
  try {
    const response = await fetch("/analyze_pcg", {
      method: "POST",
      headers: buildHeaders(),
      body: buildFormData(question),
    });
    if (!response.ok) {
      showError(await parseErrorResponse(response));
      userMessage.remove();
      return;
    }
    const result = await response.json();
    const answer = result.clinical_assessment.answer;
    if (typeof answer !== "string" || !answer.trim()) {
      throw new Error("The service returned no answer. Please try again.");
    }
    renderResults(result);
    questionInput.value = "";
    appendConversationMessage(
      "assistant",
      answer.trim().replace(/<br\s*\/?>/gi, "\n"),
    );
  } catch (error) {
    showError(error instanceof Error ? error.message : "The follow-up request failed.");
    userMessage.remove();
  } finally {
    askBtn.textContent = "Ask about this result";
    setBusy(false);
  }
});

function formatModelName(name) {
  return modelNames[name] || name.replaceAll("_", " ");
}

function formatPercent(value) {
  const score = Number(value);
  return Number.isFinite(score) ? `${(score * 100).toFixed(1)}%` : "—";
}

function addMetricCard(container, label, value, note = "") {
  const card = document.createElement("article");
  card.className = "report-metric";
  const name = document.createElement("span");
  name.textContent = label;
  const score = document.createElement("strong");
  score.textContent = value;
  const detail = document.createElement("small");
  detail.textContent = note;
  card.append(name, score, detail);
  container.appendChild(card);
}

function renderModelTable(report) {
  const tbody = document.getElementById("model-table-body");
  tbody.replaceChildren();
  report.models.forEach((model) => {
    const metrics = model.validation_recording_metrics || {};
    const row = document.createElement("tr");
    if (model.name === report.selected_model) row.classList.add("is-selected");
    const values = [
      formatModelName(model.name),
      formatPercent(metrics.precision_pathological),
      formatPercent(metrics.recall_pathological),
      formatPercent(metrics.f1_pathological),
      formatPercent(metrics.specificity_normal),
      formatPercent(metrics.roc_auc),
      formatPercent(metrics.average_precision),
    ];
    values.forEach((value, index) => {
      const cell = document.createElement(index === 0 ? "th" : "td");
      if (index === 0) cell.scope = "row";
      cell.textContent = value;
      row.appendChild(cell);
    });
    tbody.appendChild(row);
  });
}

function renderReportCharts(report) {
  const container = document.getElementById("report-charts");
  container.replaceChildren();
  Object.entries(chartDescriptions).forEach(([key, description]) => {
    const url = report.chart_urls?.[key];
    if (!url) return;
    const figure = document.createElement("figure");
    figure.className = `report-chart chart-${key.replaceAll("_", "-")}`;
    const heading = document.createElement("figcaption");
    heading.textContent = description.title;
    const image = document.createElement("img");
    image.src = url;
    image.alt = description.alt;
    image.loading = "lazy";
    figure.append(heading, image);
    container.appendChild(figure);
  });
}

function renderTestResults(report) {
  const section = document.getElementById("test-results");
  section.replaceChildren();
  const heading = document.createElement("h2");
  heading.textContent = "Held-out test";
  section.appendChild(heading);
  const heldOut = report.held_out_test;
  const note = document.createElement("p");
  if (!heldOut?.metrics) {
    note.textContent = "This run had no held-out test split, so no test score is shown.";
    section.appendChild(note);
    return;
  }

  note.textContent =
    `Evaluated after validation selected ${formatModelName(heldOut.selected_model)}. ` +
    "This test result was not used to select the model or threshold.";
  section.appendChild(note);
  const metrics = document.createElement("div");
  metrics.className = "test-metric-row";
  [
    ["Precision", heldOut.metrics.precision_pathological],
    ["Recall", heldOut.metrics.recall_pathological],
    ["F1", heldOut.metrics.f1_pathological],
    ["Specificity", heldOut.metrics.specificity_normal],
    ["ROC–AUC", heldOut.metrics.roc_auc],
  ].forEach(([label, value]) => addMetricCard(metrics, label, formatPercent(value)));
  section.appendChild(metrics);
}

function renderReport(report) {
  reportContent.classList.remove("hidden");
  document.getElementById("report-generated").textContent =
    `Completed ${new Intl.DateTimeFormat(undefined, {
      dateStyle: "medium",
      timeStyle: "short",
    }).format(new Date(report.generated_at))}`;

  const summary = document.getElementById("report-summary");
  summary.replaceChildren();
  const selected = document.createElement("strong");
  selected.textContent = `Selected on validation: ${formatModelName(report.selected_model)}`;
  const policy = document.createElement("p");
  policy.textContent = report.selection_policy;
  const context = document.createElement("span");
  context.textContent =
    `${report.validation_recordings} validation recordings · threshold ${formatPercent(report.decision_threshold)} · recording-level evaluation`;
  summary.append(selected, policy, context);

  const selectedModel = report.models.find((model) => model.name === report.selected_model);
  const metrics = selectedModel?.validation_recording_metrics || {};
  const metricCards = document.getElementById("report-metrics");
  metricCards.replaceChildren();
  addMetricCard(metricCards, "Validation recall", formatPercent(metrics.recall_pathological), "Pathological class");
  addMetricCard(metricCards, "Validation precision", formatPercent(metrics.precision_pathological), "Pathological class");
  addMetricCard(metricCards, "Validation F1", formatPercent(metrics.f1_pathological), "Precision–recall balance");
  addMetricCard(metricCards, "Validation specificity", formatPercent(metrics.specificity_normal), "Normal class");

  renderReportCharts(report);
  renderModelTable(report);
  renderTestResults(report);
}

async function selectReport(reportId) {
  reportContent.classList.add("hidden");
  reportError.classList.add("hidden");
  try {
    const response = await fetch(`/api/model-reports/${encodeURIComponent(reportId)}`);
    if (!response.ok) throw new Error(await parseErrorResponse(response));
    renderReport(await response.json());
  } catch (error) {
    reportError.textContent =
      error instanceof Error ? error.message : "The benchmark report could not be loaded.";
    reportError.classList.remove("hidden");
  }
}

async function loadReports() {
  reportLoading.classList.remove("hidden");
  reportEmpty.classList.add("hidden");
  reportError.classList.add("hidden");
  reportContent.classList.add("hidden");
  try {
    const response = await fetch("/api/model-reports");
    if (!response.ok) throw new Error(await parseErrorResponse(response));
    reportIndex = await response.json();
    reportLoading.classList.add("hidden");
    if (!reportIndex.length) {
      reportEmpty.classList.remove("hidden");
      return;
    }
    reportSelect.replaceChildren();
    reportIndex.forEach((report) => {
      const option = document.createElement("option");
      option.value = report.id;
      option.textContent =
        `${formatModelName(report.selected_model)} · ${report.model_count} models · ` +
        new Intl.DateTimeFormat(undefined, { dateStyle: "medium" }).format(
          new Date(report.generated_at),
        );
      reportSelect.appendChild(option);
    });
    await selectReport(reportIndex[0].id);
  } catch (error) {
    reportLoading.classList.add("hidden");
    reportError.textContent =
      error instanceof Error ? error.message : "Benchmark reports could not be loaded.";
    reportError.classList.remove("hidden");
  }
}

reportSelect.addEventListener("change", () => selectReport(reportSelect.value));

document.querySelectorAll("[data-view-target]").forEach((button) => {
  button.addEventListener("click", () => {
    const target = button.dataset.viewTarget;
    document.querySelectorAll(".page-view").forEach((view) => {
      view.classList.toggle("hidden", view.id !== `${target}-view`);
    });
    document.querySelectorAll(".nav-button").forEach((navButton) => {
      const isCurrent = navButton.dataset.viewTarget === target;
      navButton.classList.toggle("is-current", isCurrent);
      navButton.setAttribute("aria-pressed", String(isCurrent));
    });
    if (target === "reports") loadReports();
    document.querySelector(".site-header").scrollIntoView({ behavior: "smooth" });
  });
});

checkHealth();
