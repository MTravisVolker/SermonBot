const statusEl = document.getElementById("status");
const listEl = document.getElementById("video-list");
const urlEl = document.getElementById("source-url");
const form = document.getElementById("list-form");
const toolbar = document.getElementById("toolbar");
const selectAllBtn = document.getElementById("select-all");
const selectNoneBtn = document.getElementById("select-none");
const saveBtn = document.getElementById("save-selection");
const downloadBtn = document.getElementById("download-selected");

let currentUrl = "";
let videos = [];

function formatDuration(seconds) {
  if (seconds == null || Number.isNaN(Number(seconds))) {
    return "unknown length";
  }
  const total = Math.max(0, Math.round(Number(seconds)));
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const rest = total % 60;
  if (hours) {
    return `${hours}:${String(minutes).padStart(2, "0")}:${String(rest).padStart(2, "0")}`;
  }
  return `${minutes}:${String(rest).padStart(2, "0")}`;
}

function videoRow(video) {
  const li = document.createElement("li");
  li.dataset.id = video.id;
  const row = document.createElement("div");
  row.className = "video-row";

  const checkLabel = document.createElement("label");
  checkLabel.className = "toggle video-check";
  const checkbox = document.createElement("input");
  checkbox.type = "checkbox";
  checkbox.className = "video-selected";
  checkbox.checked = video.selected !== false;
  checkbox.setAttribute("aria-label", `Download ${video.title || video.id}`);
  checkLabel.append(checkbox);

  const info = document.createElement("div");
  info.className = "video-info";
  const title = document.createElement("strong");
  title.textContent = video.title || video.id;
  const meta = document.createElement("div");
  meta.className = "meta";
  const bits = [
    video.id,
    formatDuration(video.duration),
    video.channel || null,
    video.live_status === "was_live" ? "live recording" : null,
    video.source_tab === "streams" ? "streams" : null,
    video.already_downloaded ? "already in archive" : null,
  ].filter(Boolean);
  meta.textContent = bits.join(" · ");
  info.append(title, meta);

  const times = document.createElement("div");
  times.className = "video-times";
  const startLabel = document.createElement("label");
  startLabel.textContent = "Start";
  const start = document.createElement("input");
  start.type = "text";
  start.className = "video-start";
  start.placeholder = "beginning";
  start.value = video.start || "";
  start.setAttribute("aria-label", `Start time for ${video.title || video.id}`);
  startLabel.append(start);
  const endLabel = document.createElement("label");
  endLabel.textContent = "End";
  const end = document.createElement("input");
  end.type = "text";
  end.className = "video-end";
  end.placeholder = "end";
  end.value = video.end || "";
  end.setAttribute("aria-label", `End time for ${video.title || video.id}`);
  endLabel.append(end);
  times.append(startLabel, endLabel);

  checkbox.addEventListener("change", updateStatus);
  row.append(checkLabel, info, times);
  li.append(row);
  return li;
}

function collectSelection() {
  const rows = [...listEl.querySelectorAll("li")];
  return {
    url: currentUrl,
    videos: rows.map((row) => {
      const id = row.dataset.id;
      const source = videos.find((item) => item.id === id) || { id };
      return {
        id,
        title: source.title,
        url: source.url,
        selected: row.querySelector(".video-selected").checked,
        start: row.querySelector(".video-start").value.trim(),
        end: row.querySelector(".video-end").value.trim(),
      };
    }),
  };
}

function updateStatus() {
  const total = listEl.querySelectorAll("li").length;
  const selected = listEl.querySelectorAll(".video-selected:checked").length;
  if (!total) {
    return;
  }
  statusEl.textContent = `${total} video${total === 1 ? "" : "s"}, ${selected} checked. Uncheck any you do not want. Empty start keeps the beginning. Empty end keeps the end.`;
}

function render(payload) {
  currentUrl = payload.url || currentUrl;
  videos = payload.videos || [];
  listEl.replaceChildren();
  if (!videos.length) {
    toolbar.classList.add("hidden");
    statusEl.textContent = "No videos found at that URL.";
    return;
  }
  toolbar.classList.remove("hidden");
  for (const video of videos) {
    listEl.append(videoRow(video));
  }
  updateStatus();
}

async function readJson(response) {
  const payload = await response.json();
  if (!response.ok) {
    throw new Error(payload.error || `Request failed (${response.status})`);
  }
  return payload;
}

async function listVideos(url) {
  statusEl.textContent = "Listing videos…";
  toolbar.classList.add("hidden");
  listEl.replaceChildren();
  const response = await fetch(`/api/videos?url=${encodeURIComponent(url)}`);
  const payload = await readJson(response);
  history.replaceState(null, "", `/videos?url=${encodeURIComponent(url)}`);
  render(payload);
}

async function saveSelection() {
  const payload = collectSelection();
  const response = await fetch("/api/videos/selection", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  await readJson(response);
  const checked = payload.videos.filter((item) => item.selected).length;
  statusEl.textContent = `Saved ${checked} checked video${checked === 1 ? "" : "s"} and trim times.`;
}

async function pollDownload() {
  const response = await fetch("/api/videos/status");
  const payload = await readJson(response);
  statusEl.textContent = payload.message || payload.status;
  if (payload.status === "running") {
    window.setTimeout(pollDownload, 800);
    return;
  }
  downloadBtn.disabled = false;
}

async function downloadSelected() {
  downloadBtn.disabled = true;
  statusEl.textContent = "Saving selection and starting download…";
  const payload = collectSelection();
  const response = await fetch("/api/videos/download", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  await readJson(response);
  await pollDownload();
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const url = urlEl.value.trim();
  if (!url) {
    statusEl.textContent = "Paste a channel, playlist, or video URL.";
    return;
  }
  listVideos(url).catch((error) => {
    statusEl.textContent = error.message;
  });
});

selectAllBtn.addEventListener("click", () => {
  for (const box of listEl.querySelectorAll(".video-selected")) {
    box.checked = true;
  }
  updateStatus();
});

selectNoneBtn.addEventListener("click", () => {
  for (const box of listEl.querySelectorAll(".video-selected")) {
    box.checked = false;
  }
  updateStatus();
});

saveBtn.addEventListener("click", () => {
  saveSelection().catch((error) => {
    statusEl.textContent = error.message;
  });
});

downloadBtn.addEventListener("click", () => {
  downloadSelected().catch((error) => {
    downloadBtn.disabled = false;
    statusEl.textContent = error.message;
  });
});

const initial = new URLSearchParams(location.search).get("url") || "";
urlEl.value = initial;
if (initial) {
  listVideos(initial).catch((error) => {
    statusEl.textContent = error.message;
  });
} else {
  fetch("/api/videos/selection")
    .then((response) => response.json())
    .then((payload) => {
      if (payload.url) {
        urlEl.value = payload.url;
      }
    })
    .catch(() => {});
}
