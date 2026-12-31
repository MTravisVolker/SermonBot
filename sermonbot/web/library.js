const statusEl = document.getElementById("status");
const resultsEl = document.getElementById("results");
const searchEl = document.getElementById("search");
const form = document.getElementById("search-form");
const bannerEl = document.getElementById("transcribe-banner");

let transcribeStatus = { status: "idle" };

function formatClock(seconds) {
  if (seconds == null || Number.isNaN(Number(seconds))) {
    return "--:--";
  }
  const total = Math.max(0, Math.floor(Number(seconds)));
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const secs = total % 60;
  const mm = String(minutes).padStart(2, "0");
  const ss = String(secs).padStart(2, "0");
  return hours ? `${hours}:${mm}:${ss}` : `${mm}:${ss}`;
}

function transcribeBannerText(status) {
  const live = String(status.last_message || "");
  if (live.startsWith("Retrying ") || live.startsWith("Skipping ") || live.startsWith("Stop requested")) {
    return live;
  }
  const title = status.title || status.sermon_id || "sermon";
  const index = status.index || 0;
  const total = status.total || 0;
  const pass = status.pass_number || 1;
  return `Transcribing ${index}/${total}  ${title}, ${formatClock(status.audio_position)} / ${formatClock(status.duration)}, pass ${pass}`;
}

function activeTranscribeRuns(status) {
  if (!status || status.status !== "running") {
    return [];
  }
  if (status.passes) {
    return [status.passes["1"], status.passes["2"]].filter((item) => item && item.status === "running");
  }
  return [status];
}

function applyTranscribeMarks() {
  const activeIds = new Set();
  for (const run of activeTranscribeRuns(transcribeStatus)) {
    if (run.sermon_id) {
      activeIds.add(run.sermon_id);
    }
  }
  for (const item of resultsEl.querySelectorAll("li")) {
    item.classList.toggle("transcribing", activeIds.has(item.dataset.sermonId));
  }
}

function renderTranscribeBanner() {
  if (!bannerEl) {
    return;
  }
  const runs = activeTranscribeRuns(transcribeStatus);
  if (!runs.length) {
    bannerEl.textContent = "";
    bannerEl.classList.add("hidden");
    applyTranscribeMarks();
    return;
  }
  const lines = runs.map((run) => (
    run.sermon_id ? transcribeBannerText(run) : (run.last_message || "Transcribing…")
  ));
  bannerEl.textContent = lines.join("\n");
  bannerEl.classList.remove("hidden");
  applyTranscribeMarks();
}

async function pollTranscribeStatus() {
  try {
    const response = await fetch("/api/transcribe/status");
    transcribeStatus = await response.json();
  } catch (error) {
    transcribeStatus = { status: "idle" };
  }
  renderTranscribeBanner();
}

function jobView(payload) {
  SermonBotPipeline.renderJobPanel(payload, SermonBotPipeline.jobElements());
}

function sermonItem(sermon) {
  const li = document.createElement("li");
  li.dataset.sermonId = sermon.id;
  const row = document.createElement("div");
  row.className = "sermon-row";
  const main = document.createElement("div");
  main.className = "sermon-main";
  const link = document.createElement("a");
  link.className = "sermon-open";
  link.href = `/sermon/${encodeURIComponent(sermon.id)}`;
  const title = document.createElement("strong");
  title.className = "sermon-title";
  title.textContent = sermon.title || sermon.id;
  const meta = document.createElement("div");
  meta.className = "meta";
  const bits = [
    sermon.channel || "unknown channel",
    sermon.upload_date || "unknown date",
    sermon.status,
    sermon.has_corrected && sermon.status !== "corrected" ? "corrected" : null,
  ].filter(Boolean);
  meta.textContent = bits.join(" · ");
  link.append(title, meta);
  main.append(
    link,
    SermonBotPipeline.pipelineBlock(sermon, {
      onRunRemaining: (videoId, button) => {
        runRemaining(videoId, button).catch((error) => {
          statusEl.textContent = error.message;
        });
      },
    }),
  );
  const hasFolder = Boolean(sermon.folder);
  row.append(main, SermonBotActions.videoActions(sermon.id, sermon.url, hasFolder));
  li.append(row);
  return li;
}

async function load(query) {
  statusEl.textContent = "Loading sermons…";
  const url = query ? `/api/sermons?q=${encodeURIComponent(query)}` : "/api/sermons";
  const response = await fetch(url);
  const payload = await response.json();
  resultsEl.replaceChildren();
  const sermons = payload.sermons || [];
  if (!sermons.length) {
    statusEl.textContent = query ? "No sermons match that search." : "No sermons in the catalog yet.";
    renderTranscribeBanner();
    return;
  }
  statusEl.textContent = `${sermons.length} sermon${sermons.length === 1 ? "" : "s"}`;
  for (const sermon of sermons) {
    resultsEl.append(sermonItem(sermon));
  }
  renderTranscribeBanner();
}

async function runRemaining(videoId) {
  statusEl.textContent = "Running remaining steps…";
  await SermonBotPipeline.startSermonRemaining(videoId);
  const job = await SermonBotPipeline.pollPipelineJob((payload) => {
    jobView(payload);
    statusEl.textContent = payload.message || "Working…";
  });
  const query = searchEl.value.trim();
  await load(query);
  if (job.status === "error") {
    throw new Error(job.message || "Remaining steps failed.");
  }
  statusEl.textContent = job.message || job.status;
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const query = searchEl.value.trim();
  const next = query ? `/?q=${encodeURIComponent(query)}` : "/";
  history.replaceState(null, "", next);
  load(query);
});

const initial = new URLSearchParams(location.search).get("q") || "";
searchEl.value = initial;
load(initial);
pollTranscribeStatus();
setInterval(pollTranscribeStatus, 1000);
fetch("/api/pipeline/status")
  .then((response) => response.json())
  .then((payload) => {
    if (payload.status === "running" || (payload.messages || []).length) {
      jobView(payload);
    }
    if (payload.status === "running") {
      return SermonBotPipeline.pollPipelineJob(jobView).then(() => load(searchEl.value.trim()));
    }
    return null;
  })
  .catch(() => {});
