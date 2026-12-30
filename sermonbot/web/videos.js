const statusEl = document.getElementById("status");
const listEl = document.getElementById("video-list");
const urlEl = document.getElementById("source-url");
const form = document.getElementById("list-form");
const toolbar = document.getElementById("toolbar");
const saveBtn = document.getElementById("save-selection");
const downloadBtn = document.getElementById("download-selected");
const remainingBtn = document.getElementById("run-remaining");
const bulkBar = document.getElementById("bulk-bar");
const selectMatchingBox = document.getElementById("select-matching");
const selectedCountEl = document.getElementById("selected-count");
const shownCountEl = document.getElementById("shown-count");
const checkPageBtn = document.getElementById("check-page");
const uncheckPageBtn = document.getElementById("uncheck-page");
const checkMatchingBtn = document.getElementById("check-matching");
const uncheckMatchingBtn = document.getElementById("uncheck-matching");
const uncheckAllBtn = document.getElementById("uncheck-all");
const uncheckArchiveBtn = document.getElementById("uncheck-archive");
const jobPanel = document.getElementById("job-panel");
const jobStep = document.getElementById("job-step");
const jobProgress = document.getElementById("job-progress");
const jobProgressBar = document.getElementById("job-progress-bar");
const jobProgressLabel = document.getElementById("job-progress-label");
const jobLog = document.getElementById("job-log");
const filtersEl = document.getElementById("filters");
const pagerEl = document.getElementById("pager");
const pagePrevBtn = document.getElementById("page-prev");
const pageNextBtn = document.getElementById("page-next");
const pageLabel = document.getElementById("page-label");
const pageSizeEl = document.getElementById("page-size");
const filterTitleEl = document.getElementById("filter-title");
const filterChannelEl = document.getElementById("filter-channel");
const filterFromEl = document.getElementById("filter-from");
const filterToEl = document.getElementById("filter-to");
const filterTypeEl = document.getElementById("filter-type");
const filterMinDurationEl = document.getElementById("filter-min-duration");
const filterMaxDurationEl = document.getElementById("filter-max-duration");
const filterArchiveEl = document.getElementById("filter-archive");
const clearFiltersBtn = document.getElementById("clear-filters");

let currentUrl = "";
let videos = [];
let page = 0;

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

function isLiveVideo(video) {
  return video.live_status === "was_live" || video.source_tab === "streams";
}

function persistVisibleEdits() {
  for (const row of listEl.querySelectorAll("li")) {
    const video = videos.find((item) => item.id === row.dataset.id);
    if (!video) {
      continue;
    }
    video.selected = row.querySelector(".video-selected").checked;
    video.start = row.querySelector(".video-start").value;
    video.end = row.querySelector(".video-end").value;
  }
}

function pageSize() {
  if (pageSizeEl.value === "all") {
    return Math.max(filteredVideos().length, 1);
  }
  return Number(pageSizeEl.value) || 10;
}

function filteredVideos() {
  const title = filterTitleEl.value.trim().toLowerCase();
  const channel = filterChannelEl.value.trim().toLowerCase();
  const from = filterFromEl.value;
  const to = filterToEl.value;
  const type = filterTypeEl.value;
  const minMinutes = filterMinDurationEl.value === "" ? null : Number(filterMinDurationEl.value);
  const maxMinutes = filterMaxDurationEl.value === "" ? null : Number(filterMaxDurationEl.value);
  const archive = filterArchiveEl.value;
  return videos.filter((video) => {
    if (title && !String(video.title || video.id).toLowerCase().includes(title)) {
      return false;
    }
    if (channel && !String(video.channel || "").toLowerCase().includes(channel)) {
      return false;
    }
    if (from || to) {
      const date = video.upload_date || "";
      if (!date) {
        return false;
      }
      if (from && date < from) {
        return false;
      }
      if (to && date > to) {
        return false;
      }
    }
    if (type === "live" && !isLiveVideo(video)) {
      return false;
    }
    if (type === "regular" && isLiveVideo(video)) {
      return false;
    }
    if (minMinutes != null && !Number.isNaN(minMinutes)) {
      if (video.duration == null || Number(video.duration) < minMinutes * 60) {
        return false;
      }
    }
    if (maxMinutes != null && !Number.isNaN(maxMinutes)) {
      if (video.duration == null || Number(video.duration) > maxMinutes * 60) {
        return false;
      }
    }
    if (archive === "saved" && !video.already_downloaded) {
      return false;
    }
    if (archive === "new" && video.already_downloaded) {
      return false;
    }
    return true;
  });
}

function pageCount(matches) {
  const size = pageSizeEl.value === "all" ? Math.max(matches.length, 1) : pageSize();
  return Math.max(1, Math.ceil(matches.length / size) || 1);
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
  checkbox.setAttribute("aria-label", video.title || video.id);
  checkLabel.append(checkbox);

  const info = document.createElement("div");
  info.className = "video-info";
  const title = document.createElement("strong");
  title.textContent = video.title || video.id;
  const meta = document.createElement("div");
  meta.className = "meta";
  const bits = [
    video.id,
    video.upload_date || null,
    formatDuration(video.duration),
    video.channel || null,
    isLiveVideo(video) ? "live recording" : "regular",
    video.already_downloaded ? "already in archive" : null,
  ].filter(Boolean);
  meta.textContent = bits.join(" · ");
  info.append(
    title,
    meta,
    SermonBotPipeline.pipelineBlock(video, {
      start: video.start || "",
      end: video.end || "",
      allowRemaining: false,
    }),
    SermonBotActions.videoActions(video.id, video.url, Boolean(video.already_downloaded)),
  );

  const times = document.createElement("div");
  times.className = "video-times";
  const startLabel = document.createElement("label");
  startLabel.textContent = "Start";
  const start = document.createElement("input");
  start.type = "text";
  start.className = "video-start";
  start.placeholder = "beginning of recording";
  start.value = video.start || "";
  start.setAttribute("aria-label", `Start time for ${video.title || video.id}`);
  startLabel.append(start);
  const endLabel = document.createElement("label");
  endLabel.textContent = "End";
  const end = document.createElement("input");
  end.type = "text";
  end.className = "video-end";
  end.placeholder = "end of recording";
  end.value = video.end || "";
  end.setAttribute("aria-label", `End time for ${video.title || video.id}`);
  endLabel.append(end);
  times.append(startLabel, endLabel);

  checkbox.addEventListener("change", () => {
    persistVisibleEdits();
    updateSelectionUi();
  });
  start.addEventListener("change", persistVisibleEdits);
  end.addEventListener("change", persistVisibleEdits);
  row.append(checkLabel, info, times);
  li.append(row);
  return li;
}

function collectSelection() {
  persistVisibleEdits();
  return {
    url: currentUrl,
    videos: videos.map((video) => ({
      id: video.id,
      title: video.title,
      url: video.url,
      selected: video.selected !== false,
      start: String(video.start || "").trim(),
      end: String(video.end || "").trim(),
    })),
  };
}

function honestProgress(progress) {
  if (!progress || typeof progress !== "object") {
    return null;
  }
  const done = Number(progress.done);
  const total = Number(progress.total);
  if (!Number.isFinite(done) || !Number.isFinite(total) || total <= 0) {
    return null;
  }
  return { done: Math.max(0, Math.min(done, total)), total };
}

function renderJob(payload) {
  SermonBotPipeline.renderJobPanel(payload, {
    panel: jobPanel,
    step: jobStep,
    progress: jobProgress,
    bar: jobProgressBar,
    label: jobProgressLabel,
    log: jobLog,
  });
  SermonBotPipeline.markCurrentVideoStep(payload);
}

function isSelected(video) {
  return video.selected !== false;
}

function currentPageVideos() {
  const matches = filteredVideos();
  const size = pageSizeEl.value === "all" ? Math.max(matches.length, 1) : pageSize();
  const start = page * size;
  return matches.slice(start, start + size);
}

function matchingSelectionState() {
  const matches = filteredVideos();
  const selectedCount = matches.filter(isSelected).length;
  return {
    matches,
    selectedCount,
    all: matches.length > 0 && selectedCount === matches.length,
    none: selectedCount === 0,
    partial: selectedCount > 0 && selectedCount < matches.length,
  };
}

function updateBulkBar() {
  const hasList = videos.length > 0;
  bulkBar.classList.toggle("hidden", !hasList);
  if (!hasList) {
    selectMatchingBox.checked = false;
    selectMatchingBox.indeterminate = false;
    return;
  }
  const selected = videos.filter(isSelected).length;
  const shown = filteredVideos().length;
  selectedCountEl.textContent = `${selected} selected`;
  shownCountEl.textContent = `${shown} shown of ${videos.length} video${videos.length === 1 ? "" : "s"}`;

  const { matches, all, none, partial } = matchingSelectionState();
  selectMatchingBox.checked = all;
  selectMatchingBox.indeterminate = partial;
  selectMatchingBox.disabled = matches.length === 0;

  const pageVideos = currentPageVideos();
  const pageSelected = pageVideos.filter(isSelected).length;
  checkPageBtn.disabled = pageVideos.length === 0 || pageSelected === pageVideos.length;
  uncheckPageBtn.disabled = pageSelected === 0;
  checkMatchingBtn.disabled = matches.length === 0 || all;
  uncheckMatchingBtn.disabled = none;
  uncheckAllBtn.disabled = selected === 0;
  uncheckArchiveBtn.disabled = !videos.some((video) => video.already_downloaded && isSelected(video));
}

function updateStatus() {
  const matches = filteredVideos();
  const selected = videos.filter(isSelected).length;
  if (!videos.length) {
    return;
  }
  const shown = matches.length;
  const undated = (filterFromEl.value || filterToEl.value)
    ? videos.filter((video) => !video.upload_date).length
    : 0;
  const extra = undated
    ? ` ${undated} video${undated === 1 ? "" : "s"} without a listing date ${undated === 1 ? "is" : "are"} hidden while a date range is set.`
    : "";
  statusEl.textContent = `${shown} shown of ${videos.length} video${videos.length === 1 ? "" : "s"}, ${selected} selected. Uncheck any you do not want. Empty start uses the beginning of the recording. Empty end uses the end of the recording.${extra}`;
}

function updateSelectionUi() {
  updateStatus();
  updateBulkBar();
}

function applyBulkSelection(mutate) {
  persistVisibleEdits();
  mutate();
  renderPage({ persist: false });
}

function renderPage({ persist = true } = {}) {
  if (persist) {
    persistVisibleEdits();
  }
  const matches = filteredVideos();
  const pages = pageCount(matches);
  if (page >= pages) {
    page = pages - 1;
  }
  if (page < 0) {
    page = 0;
  }
  const size = pageSizeEl.value === "all" ? Math.max(matches.length, 1) : pageSize();
  const start = page * size;
  const slice = matches.slice(start, start + size);
  listEl.replaceChildren();
  for (const video of slice) {
    listEl.append(videoRow(video));
  }
  const hasList = videos.length > 0;
  toolbar.classList.toggle("hidden", !hasList);
  filtersEl.classList.toggle("hidden", !hasList);
  pagerEl.classList.toggle("hidden", !hasList);
  bulkBar.classList.toggle("hidden", !hasList);
  pagePrevBtn.disabled = page <= 0;
  pageNextBtn.disabled = page >= pages - 1;
  if (!matches.length && hasList) {
    pageLabel.textContent = "No videos match these filters.";
  } else if (hasList) {
    const first = matches.length ? start + 1 : 0;
    const last = start + slice.length;
    pageLabel.textContent = `Page ${page + 1} of ${pages} · ${first}–${last} of ${matches.length}`;
  } else {
    pageLabel.textContent = "";
  }
  updateSelectionUi();
}

function render(payload) {
  currentUrl = payload.url || currentUrl;
  videos = (payload.videos || []).map((video) => ({
    ...video,
    selected: video.selected !== false,
    start: video.start || "",
    end: video.end || "",
  }));
  page = 0;
  if (!videos.length) {
    toolbar.classList.add("hidden");
    filtersEl.classList.add("hidden");
    pagerEl.classList.add("hidden");
    bulkBar.classList.add("hidden");
    listEl.replaceChildren();
    statusEl.textContent = "No videos found at that URL.";
    return;
  }
  renderPage();
}

async function readJson(response) {
  const payload = await response.json();
  if (!response.ok) {
    throw new Error(payload.error || `Request failed (${response.status})`);
  }
  return payload;
}

function wait(ms) {
  return new Promise((resolve) => {
    window.setTimeout(resolve, ms);
  });
}

async function pollJob() {
  while (true) {
    const response = await fetch("/api/videos/status");
    const payload = await readJson(response);
    renderJob(payload);
    if (payload.status !== "running") {
      downloadBtn.disabled = false;
      if (remainingBtn) {
        remainingBtn.disabled = false;
      }
      return payload;
    }
    statusEl.textContent = payload.message || "Working…";
    await wait(400);
  }
}

async function listVideos(url) {
  persistVisibleEdits();
  statusEl.textContent = "Listing videos…";
  toolbar.classList.add("hidden");
  filtersEl.classList.add("hidden");
  pagerEl.classList.add("hidden");
  bulkBar.classList.add("hidden");
  listEl.replaceChildren();
  jobPanel.classList.remove("hidden");
  jobStep.textContent = "Listing videos…";
  jobProgress.classList.add("hidden");
  jobLog.replaceChildren();
  const response = await fetch("/api/videos/list", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ url }),
  });
  await readJson(response);
  history.replaceState(null, "", `/videos?url=${encodeURIComponent(url)}`);
  const payload = await pollJob();
  if (payload.status === "error") {
    throw new Error(payload.message || "Listing failed.");
  }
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

async function downloadSelected() {
  downloadBtn.disabled = true;
  if (remainingBtn) {
    remainingBtn.disabled = true;
  }
  statusEl.textContent = "Saving selection and starting download…";
  const payload = collectSelection();
  const response = await fetch("/api/videos/download", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  await readJson(response);
  const job = await pollJob();
  if (job.status === "error") {
    throw new Error(job.message || "Download failed.");
  }
  statusEl.textContent = job.message || job.status;
}

async function runRemainingSelected() {
  downloadBtn.disabled = true;
  remainingBtn.disabled = true;
  statusEl.textContent = "Saving selection and running remaining steps…";
  const payload = collectSelection();
  const response = await fetch("/api/videos/remaining", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  await readJson(response);
  const job = await pollJob();
  if (currentUrl) {
    const listed = await fetch(`/api/videos?url=${encodeURIComponent(currentUrl)}`);
    const listedPayload = await listed.json();
    if (listed.ok) {
      render(listedPayload);
    }
  }
  if (job.status === "error") {
    throw new Error(job.message || "Remaining steps failed.");
  }
  statusEl.textContent = job.message || job.status;
}

function applyFilters() {
  persistVisibleEdits();
  page = 0;
  renderPage();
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

selectMatchingBox.addEventListener("change", () => {
  const shouldSelect = selectMatchingBox.checked;
  applyBulkSelection(() => {
    for (const video of filteredVideos()) {
      video.selected = shouldSelect;
    }
  });
});

checkPageBtn.addEventListener("click", () => {
  applyBulkSelection(() => {
    for (const video of currentPageVideos()) {
      video.selected = true;
    }
  });
});

uncheckPageBtn.addEventListener("click", () => {
  applyBulkSelection(() => {
    for (const video of currentPageVideos()) {
      video.selected = false;
    }
  });
});

checkMatchingBtn.addEventListener("click", () => {
  applyBulkSelection(() => {
    for (const video of filteredVideos()) {
      video.selected = true;
    }
  });
});

uncheckMatchingBtn.addEventListener("click", () => {
  applyBulkSelection(() => {
    for (const video of filteredVideos()) {
      video.selected = false;
    }
  });
});

uncheckAllBtn.addEventListener("click", () => {
  applyBulkSelection(() => {
    for (const video of videos) {
      video.selected = false;
    }
  });
});

uncheckArchiveBtn.addEventListener("click", () => {
  applyBulkSelection(() => {
    for (const video of videos) {
      if (video.already_downloaded) {
        video.selected = false;
      }
    }
  });
});

saveBtn.addEventListener("click", () => {
  saveSelection().catch((error) => {
    statusEl.textContent = error.message;
  });
});

downloadBtn.addEventListener("click", () => {
  downloadSelected().catch((error) => {
    downloadBtn.disabled = false;
    if (remainingBtn) {
      remainingBtn.disabled = false;
    }
    statusEl.textContent = error.message;
  });
});

remainingBtn.addEventListener("click", () => {
  runRemainingSelected().catch((error) => {
    downloadBtn.disabled = false;
    remainingBtn.disabled = false;
    statusEl.textContent = error.message;
  });
});

pagePrevBtn.addEventListener("click", () => {
  persistVisibleEdits();
  page -= 1;
  renderPage();
});

pageNextBtn.addEventListener("click", () => {
  persistVisibleEdits();
  page += 1;
  renderPage();
});

pageSizeEl.addEventListener("change", () => {
  persistVisibleEdits();
  page = 0;
  renderPage();
});

for (const el of [
  filterTitleEl,
  filterChannelEl,
  filterFromEl,
  filterToEl,
  filterTypeEl,
  filterMinDurationEl,
  filterMaxDurationEl,
  filterArchiveEl,
]) {
  el.addEventListener("input", applyFilters);
  el.addEventListener("change", applyFilters);
}

clearFiltersBtn.addEventListener("click", () => {
  filterTitleEl.value = "";
  filterChannelEl.value = "";
  filterFromEl.value = "";
  filterToEl.value = "";
  filterTypeEl.value = "";
  filterMinDurationEl.value = "";
  filterMaxDurationEl.value = "";
  filterArchiveEl.value = "";
  applyFilters();
});

filtersEl.addEventListener("submit", (event) => {
  event.preventDefault();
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
