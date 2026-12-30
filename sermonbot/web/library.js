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
  const title = status.title || status.sermon_id || "sermon";
  const index = status.index || 0;
  const total = status.total || 0;
  const pass = status.pass_number || 1;
  return `Transcribing ${index}/${total}  ${title}, ${formatClock(status.audio_position)} / ${formatClock(status.duration)}, pass ${pass}`;
}

function applyTranscribeMarks() {
  const running = transcribeStatus && transcribeStatus.status === "running";
  const currentId = running ? transcribeStatus.sermon_id : null;
  for (const item of resultsEl.querySelectorAll("li")) {
    item.classList.toggle("transcribing", Boolean(currentId && item.dataset.sermonId === currentId));
  }
}

function renderTranscribeBanner() {
  if (!bannerEl) {
    return;
  }
  const running = transcribeStatus && transcribeStatus.status === "running";
  if (!running) {
    bannerEl.textContent = "";
    bannerEl.classList.add("hidden");
    applyTranscribeMarks();
    return;
  }
  bannerEl.textContent = transcribeStatus.sermon_id
    ? transcribeBannerText(transcribeStatus)
    : (transcribeStatus.last_message || "Transcribing…");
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

function sermonItem(sermon) {
  const li = document.createElement("li");
  li.dataset.sermonId = sermon.id;
  const row = document.createElement("div");
  row.className = "sermon-row";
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
  const hasFolder = Boolean(sermon.folder);
  row.append(link, SermonBotActions.videoActions(sermon.id, sermon.url, hasFolder));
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
