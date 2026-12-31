const sermonId = decodeURIComponent(location.pathname.split("/").filter(Boolean).pop() || "");
const audio = document.getElementById("audio");
const transcriptEl = document.getElementById("transcript");
const titleEl = document.getElementById("title");
const metaEl = document.getElementById("meta");
const saveStatus = document.getElementById("save-status");
const speedEl = document.getElementById("speed");
const confidenceToggle = document.getElementById("confidence-toggle");
const thresholdEl = document.getElementById("threshold");
const thresholdValue = document.getElementById("threshold-value");
const findEl = document.getElementById("find");
const replaceEl = document.getElementById("replace");
const matchCaseEl = document.getElementById("match-case");
const findStatus = document.getElementById("find-status");
const machinePanel = document.getElementById("machine-panel");
const machineText = document.getElementById("machine-text");
const diffPanel = document.getElementById("diff-panel");
const diffList = document.getElementById("diff-list");
const diffPage = document.getElementById("diff-page");
const videoActionsEl = document.getElementById("video-actions");
const pipelinePanel = document.getElementById("pipeline-panel");
const transcribeBannerEl = document.getElementById("transcribe-banner");
const deleteSelectedBtn = document.getElementById("delete-selected");

let sermon = null;
let working = null;
let machine = null;
let dirty = false;
let saveTimer = null;
let findIndex = -1;
let editing = false;
let saveInFlight = false;
let saveAgain = false;
let editRevision = 0;
let selectionAnchor = null;
let selectionStart = null;
let selectionEnd = null;
let dragSelecting = false;
let dragMoved = false;
let dragStartIndex = null;
let lastDeletion = null;
const AUTOSAVE_MS = 800;

function clone(value) {
  return JSON.parse(JSON.stringify(value));
}

function allWords() {
  const words = [];
  for (const segment of working.segments || []) {
    for (const word of segment.words || []) {
      words.push(word);
    }
  }
  return words;
}

function wordByIndex(index) {
  return allWords()[index] || null;
}

function wordNodes() {
  return [...transcriptEl.querySelectorAll(".word")];
}

function flagClass(word) {
  if (!confidenceToggle.checked || word.edited || word.probability == null) {
    return "";
  }
  const threshold = Number(thresholdEl.value);
  const probability = Number(word.probability);
  if (probability >= threshold) {
    return "";
  }
  if (probability < threshold - 0.2) {
    return "flag-low";
  }
  if (probability < threshold - 0.1) {
    return "flag-mid";
  }
  return "flag-high";
}

function setSaveStatus(text) {
  saveStatus.textContent = text;
}

function markDirty() {
  dirty = true;
  editRevision += 1;
  setSaveStatus("Unsaved changes");
  scheduleSave();
}

function scheduleSave() {
  clearTimeout(saveTimer);
  saveTimer = setTimeout(() => {
    saveNow().catch((error) => setSaveStatus(`Save failed: ${error.message}`));
  }, AUTOSAVE_MS);
}

async function saveNow() {
  if (!working) {
    return;
  }
  clearTimeout(saveTimer);
  if (saveInFlight) {
    saveAgain = true;
    return;
  }
  saveInFlight = true;
  const revision = editRevision;
  setSaveStatus("Saving…");
  try {
    const response = await fetch(`/api/sermons/${encodeURIComponent(sermonId)}/corrected`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(working),
    });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.error || "Save failed");
    }
    if (editRevision !== revision) {
      dirty = true;
      saveAgain = true;
    } else {
      if (payload.working) {
        working = clone(payload.working);
      }
      dirty = false;
      if (!editing) {
        render();
      }
    }
    if (sermon) {
      sermon.source = "corrected";
    }
    metaEl.textContent = [sermon?.channel || sermon?.info?.channel, sermon?.upload_date || sermon?.info?.upload_date, "corrected transcript"]
      .filter(Boolean)
      .join(" · ");
    if (!dirty) {
      setSaveStatus(`Saved ${payload.updated_at || ""}`.trim());
    }
  } finally {
    saveInFlight = false;
    if (saveAgain) {
      saveAgain = false;
      scheduleSave();
    }
  }
}

function selectedRange() {
  if (selectionStart == null || selectionEnd == null) {
    return null;
  }
  return [Math.min(selectionStart, selectionEnd), Math.max(selectionStart, selectionEnd)];
}

function hasSelection() {
  return Boolean(selectedRange());
}

function paintSelection() {
  const range = selectedRange();
  for (const node of wordNodes()) {
    const index = Number(node.dataset.index);
    node.classList.toggle("selected", Boolean(range && index >= range[0] && index <= range[1]));
  }
  if (deleteSelectedBtn) {
    deleteSelectedBtn.classList.toggle("hidden", !range);
  }
}

function setSelection(start, end) {
  selectionStart = start;
  selectionEnd = end;
  paintSelection();
}

function clearSelection() {
  selectionStart = null;
  selectionEnd = null;
  paintSelection();
}

function deleteWordsInRange(from, to) {
  let index = 0;
  for (const segment of working.segments || []) {
    const kept = [];
    for (const word of segment.words || []) {
      if (index < from || index > to) {
        kept.push(word);
      }
      index += 1;
    }
    segment.words = kept;
  }
}

function deleteSelected() {
  if (editing || !working) {
    return;
  }
  const range = selectedRange();
  if (!range) {
    return;
  }
  lastDeletion = clone(working);
  deleteWordsInRange(range[0], range[1]);
  clearSelection();
  markDirty();
  render();
  saveNow().catch((error) => setSaveStatus(`Save failed: ${error.message}`));
}

function undoDeletion() {
  if (!lastDeletion || editing) {
    return;
  }
  working = clone(lastDeletion);
  lastDeletion = null;
  clearSelection();
  markDirty();
  render();
  saveNow().catch((error) => setSaveStatus(`Save failed: ${error.message}`));
}

function bindWordSelection(span, word) {
  span.addEventListener("mousedown", (event) => {
    if (editing || event.button !== 0) {
      return;
    }
    const index = Number(span.dataset.index);
    if (event.shiftKey) {
      event.preventDefault();
      const anchor = selectionAnchor == null ? index : selectionAnchor;
      selectionAnchor = anchor;
      setSelection(anchor, index);
      dragSelecting = false;
      dragMoved = false;
      return;
    }
    event.preventDefault();
    dragSelecting = true;
    dragMoved = false;
    dragStartIndex = index;
    selectionAnchor = index;
    transcriptEl.classList.add("selecting");
  });
  span.addEventListener("mouseenter", () => {
    if (!dragSelecting || dragStartIndex == null) {
      return;
    }
    const index = Number(span.dataset.index);
    if (index !== dragStartIndex) {
      dragMoved = true;
    }
    if (dragMoved) {
      setSelection(dragStartIndex, index);
    }
  });
  span.addEventListener("click", (event) => {
    if (event.shiftKey || dragMoved) {
      event.preventDefault();
      dragMoved = false;
      return;
    }
    clearSelection();
    playFromWord(word, span);
  });
}

function render() {
  transcriptEl.replaceChildren();
  let wordCounter = 0;
  for (const segment of working.segments || []) {
    const p = document.createElement("p");
    p.className = "segment";
    (segment.words || []).forEach((word, index) => {
      const span = document.createElement("span");
      span.className = "word";
      span.dataset.index = String(wordCounter);
      span.dataset.segment = String(segment.id ?? "");
      span.dataset.word = String(index);
      span.textContent = word.word;
      const flag = flagClass(word);
      if (flag) {
        span.classList.add(flag);
      }
      if (word.edited) {
        span.classList.add("edited");
      }
      bindWordSelection(span, word);
      span.addEventListener("dblclick", (event) => {
        event.preventDefault();
        beginEdit(span);
      });
      p.append(span, document.createTextNode(" "));
      wordCounter += 1;
    });
    transcriptEl.append(p);
  }
  paintSelection();
}

function playFromWord(word, span) {
  if (editing) {
    return;
  }
  audio.currentTime = Number(word.start) || 0;
  audio.play().catch(() => {});
  highlightActive(span);
}

function highlightActive(activeSpan) {
  for (const node of wordNodes()) {
    node.classList.toggle("active", node === activeSpan);
  }
}

function currentWordNode(time) {
  const words = allWords();
  const nodes = wordNodes();
  for (let i = 0; i < words.length; i += 1) {
    const start = Number(words[i].start) || 0;
    const end = Number(words[i].end) || start;
    if (time >= start && time < end) {
      return nodes[i];
    }
  }
  return null;
}

function beginEdit(span) {
  if (editing) {
    return;
  }
  const index = Number(span.dataset.index);
  const word = wordByIndex(index);
  if (!word) {
    return;
  }
  editing = true;
  clearSelection();
  const input = document.createElement("input");
  input.type = "text";
  input.value = word.word;
  span.replaceChildren(input);
  input.focus();
  input.select();

  const finish = (commit) => {
    if (!editing) {
      return;
    }
    editing = false;
    const live = wordByIndex(index);
    const next = input.value.trim();
    if (commit && live && next && next !== live.word) {
      live.word = next;
      live.edited = true;
      delete live.probability;
      markDirty();
    }
    render();
  };

  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      finish(true);
    } else if (event.key === "Escape") {
      event.preventDefault();
      finish(false);
    }
  });
  input.addEventListener("blur", () => finish(true));
}

function nextFlagged() {
  const words = allWords();
  const nodes = wordNodes();
  const threshold = Number(thresholdEl.value);
  const active = nodes.findIndex((node) => node.classList.contains("active"));
  for (let step = 1; step <= words.length; step += 1) {
    const index = (active + step + words.length) % words.length;
    const word = words[index];
    if (!word.edited && word.probability != null && Number(word.probability) < threshold) {
      playFromWord(word, nodes[index]);
      nodes[index].scrollIntoView({ block: "center", behavior: "smooth" });
      return;
    }
  }
}

function haystack(value) {
  return matchCaseEl.checked ? value : value.toLowerCase();
}

function findMatches() {
  const needle = haystack(findEl.value);
  if (!needle) {
    return [];
  }
  return allWords()
    .map((word, index) => ({ word, index }))
    .filter(({ word }) => haystack(word.word).includes(needle));
}

function paintMatches(matches, current) {
  const nodes = wordNodes();
  nodes.forEach((node) => node.classList.remove("match"));
  for (const match of matches) {
    nodes[match.index]?.classList.add("match");
  }
  if (current >= 0 && matches[current]) {
    const node = nodes[matches[current].index];
    node?.scrollIntoView({ block: "center", behavior: "smooth" });
  }
}

function findNext() {
  const matches = findMatches();
  if (!matches.length) {
    findIndex = -1;
    paintMatches([], -1);
    findStatus.textContent = findEl.value ? "No matches" : "";
    return;
  }
  findIndex = (findIndex + 1) % matches.length;
  paintMatches(matches, findIndex);
  findStatus.textContent = `${findIndex + 1} of ${matches.length}`;
}

function replaceCurrent() {
  const matches = findMatches();
  if (!matches.length) {
    findStatus.textContent = "No matches";
    return;
  }
  if (findIndex < 0) {
    findIndex = 0;
  }
  const match = matches[findIndex];
  applyReplace(match.word, findEl.value, replaceEl.value);
  markDirty();
  render();
  findNext();
}

function applyReplace(word, findValue, replaceValue) {
  const source = word.word;
  const next = matchCaseEl.checked
    ? source.split(findValue).join(replaceValue)
    : source.replace(new RegExp(escapeRegExp(findValue), "ig"), replaceValue);
  if (next !== source) {
    word.word = next;
    word.edited = true;
    delete word.probability;
  }
}

function escapeRegExp(value) {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function replaceAll() {
  const needle = findEl.value;
  if (!needle) {
    return;
  }
  let count = 0;
  for (const word of allWords()) {
    const before = word.word;
    applyReplace(word, needle, replaceEl.value);
    if (word.word !== before) {
      count += 1;
    }
  }
  if (count) {
    markDirty();
    render();
  }
  findStatus.textContent = count ? `Replaced ${count}` : "No matches";
}

function renderDiff(payload) {
  diffList.replaceChildren();
  const differences = payload.differences || [];
  if (!differences.length) {
    const empty = document.createElement("li");
    empty.textContent = "The two transcripts match.";
    diffList.append(empty);
    return;
  }
  differences.forEach((item, index) => {
    const li = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    button.className = "diff-item";
    button.textContent = `${index + 1}. ${item.timestamp || "no timestamp"} · ${item.op}: ${item.first || "—"} → ${item.second || "—"}`;
    button.addEventListener("click", () => {
      if (item.start == null) {
        return;
      }
      audio.currentTime = Number(item.start) || 0;
      audio.play().catch(() => {});
    });
    li.append(button);
    diffList.append(li);
  });
}

async function showDiff() {
  diffPanel.classList.remove("hidden");
  if (sermon?.diff) {
    renderDiff(sermon.diff);
    return;
  }
  const response = await fetch(`/api/sermons/${encodeURIComponent(sermonId)}/diff`);
  const payload = await response.json();
  if (!response.ok) {
    diffList.replaceChildren();
    const empty = document.createElement("li");
    empty.textContent = payload.error || "No difference list yet. Run sermonbot transcribe --second-pass.";
    diffList.append(empty);
    return;
  }
  if (sermon) {
    sermon.diff = payload;
  }
  renderDiff(payload);
}

function showMachine() {
  machinePanel.classList.remove("hidden");
  const lines = (machine.segments || []).map((segment) => {
    const words = (segment.words || [])
      .map((word) => {
        const score = word.probability == null ? "" : ` (${Number(word.probability).toFixed(2)})`;
        return `${word.word}${score}`;
      })
      .join(" ");
    return words || segment.text || "";
  });
  machineText.textContent = lines.join("\n\n");
}

function renderPipeline(payload, currentStep) {
  if (!pipelinePanel) {
    return;
  }
  pipelinePanel.replaceChildren(
    SermonBotPipeline.pipelineBlock(payload, {
      currentStep,
      onRunRemaining: (videoId) => {
        runRemaining(videoId).catch((error) => setSaveStatus(error.message));
      },
    }),
  );
}

async function runRemaining(videoId) {
  setSaveStatus("Running remaining steps…");
  await SermonBotPipeline.startSermonRemaining(videoId);
  const job = await SermonBotPipeline.pollPipelineJob((status) => {
    SermonBotPipeline.renderJobPanel(status, SermonBotPipeline.jobElements());
    setSaveStatus(status.message || "Working…");
    if (sermon) {
      renderPipeline(sermon, status.step || "");
    }
  });
  await load();
  if (job.status === "error") {
    throw new Error(job.message || "Remaining steps failed.");
  }
  setSaveStatus(job.message || "Remaining steps finished");
}

function sermonTitle(payload) {
  return payload.title || payload.catalog?.title || payload.info?.title || sermonId;
}

function sermonMeta(payload, sourceLabel) {
  return [
    payload.channel || payload.catalog?.channel || payload.info?.channel,
    payload.upload_date || payload.catalog?.upload_date || payload.info?.upload_date,
    sourceLabel,
  ]
    .filter(Boolean)
    .join(" · ");
}

async function load() {
  const response = await fetch(`/api/sermons/${encodeURIComponent(sermonId)}`);
  const payload = await response.json();
  if (!response.ok) {
    titleEl.textContent = payload.error || "Could not load sermon";
    return;
  }
  sermon = payload;
  machine = payload.machine;
  working = clone(payload.working || payload.machine);
  selectionAnchor = null;
  lastDeletion = null;
  clearSelection();
  const title = sermonTitle(payload);
  titleEl.textContent = title;
  document.title = title;
  if (videoActionsEl) {
    videoActionsEl.replaceChildren(
      SermonBotActions.videoActions(
        payload.id || sermonId,
        SermonBotActions.sermonStoredUrl(payload),
        Boolean(payload.folder),
      ),
    );
  }
  renderPipeline(payload);
  if (payload.has_audio) {
    audio.src = `/api/sermons/${encodeURIComponent(sermonId)}/audio`;
  } else {
    audio.removeAttribute("src");
    audio.load();
  }
  if (!working) {
    metaEl.textContent = sermonMeta(payload, null);
    transcriptEl.textContent = "This sermon does not have a transcript yet.";
    setSaveStatus("No transcript");
    return;
  }
  diffPage.href = `/sermon/${encodeURIComponent(sermonId)}/diff`;
  metaEl.textContent = sermonMeta(
    payload,
    payload.source === "corrected" ? "corrected transcript" : "machine transcript",
  );
  render();
  setSaveStatus(payload.source === "corrected" ? "Loaded corrected transcript" : "Loaded machine transcript");
}

speedEl.addEventListener("change", () => {
  audio.playbackRate = Number(speedEl.value);
});
confidenceToggle.addEventListener("change", render);
thresholdEl.addEventListener("input", () => {
  thresholdValue.textContent = Number(thresholdEl.value).toFixed(2);
  render();
});
document.getElementById("next-flag").addEventListener("click", nextFlagged);
document.getElementById("save-now").addEventListener("click", () => {
  saveNow().catch((error) => setSaveStatus(`Save failed: ${error.message}`));
});
document.getElementById("show-machine").addEventListener("click", showMachine);
document.getElementById("close-machine").addEventListener("click", () => machinePanel.classList.add("hidden"));
document.getElementById("show-diff").addEventListener("click", () => {
  showDiff().catch((error) => setSaveStatus(`Could not load differences: ${error.message}`));
});
document.getElementById("close-diff").addEventListener("click", () => diffPanel.classList.add("hidden"));
document.getElementById("find-next").addEventListener("click", findNext);
document.getElementById("replace-one").addEventListener("click", replaceCurrent);
document.getElementById("replace-all").addEventListener("click", replaceAll);
if (deleteSelectedBtn) {
  deleteSelectedBtn.addEventListener("click", deleteSelected);
}
document.addEventListener("mouseup", () => {
  dragSelecting = false;
  dragStartIndex = null;
  transcriptEl.classList.remove("selecting");
});

audio.addEventListener("timeupdate", () => {
  const node = currentWordNode(audio.currentTime);
  if (node) {
    highlightActive(node);
  }
});

document.addEventListener("keydown", (event) => {
  const tag = (event.target && event.target.tagName) || "";
  if (editing || tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") {
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "s") {
      event.preventDefault();
      saveNow().catch((error) => setSaveStatus(`Save failed: ${error.message}`));
    }
    return;
  }
  if (event.code === "Space") {
    event.preventDefault();
    if (audio.paused) {
      audio.play().catch(() => {});
    } else {
      audio.pause();
    }
  } else if (event.key === "ArrowLeft") {
    event.preventDefault();
    audio.currentTime = Math.max(0, audio.currentTime - 3);
  } else if (event.key.toLowerCase() === "n") {
    nextFlagged();
  } else if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "s") {
    event.preventDefault();
    saveNow().catch((error) => setSaveStatus(`Save failed: ${error.message}`));
  } else if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z") {
    event.preventDefault();
    undoDeletion();
  } else if (event.key === "Escape") {
    clearSelection();
  } else if (event.key === "Delete" || event.key === "Backspace") {
    if (hasSelection()) {
      event.preventDefault();
      deleteSelected();
    }
  }
});

window.addEventListener("beforeunload", (event) => {
  if (!dirty) {
    return;
  }
  event.preventDefault();
  event.returnValue = "";
});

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

function editorTranscribeRun(status) {
  if (!status || status.status !== "running") {
    return null;
  }
  if (status.passes) {
    for (const key of ["1", "2"]) {
      const run = status.passes[key];
      if (run && run.status === "running" && run.sermon_id === sermonId) {
        return run;
      }
    }
    return null;
  }
  return status.sermon_id === sermonId ? status : null;
}

function renderEditorTranscribeBanner(status) {
  if (!transcribeBannerEl) {
    return;
  }
  const run = editorTranscribeRun(status);
  if (!run) {
    transcribeBannerEl.textContent = "";
    transcribeBannerEl.classList.add("hidden");
    return;
  }
  transcribeBannerEl.textContent = transcribeBannerText(run);
  transcribeBannerEl.classList.remove("hidden");
}

async function pollTranscribeStatus() {
  try {
    const response = await fetch("/api/transcribe/status");
    renderEditorTranscribeBanner(await response.json());
  } catch (error) {
    renderEditorTranscribeBanner({ status: "idle" });
  }
}

load().catch((error) => {
  titleEl.textContent = "Could not load sermon";
  setSaveStatus(error.message);
});
pollTranscribeStatus();
setInterval(pollTranscribeStatus, 1000);
