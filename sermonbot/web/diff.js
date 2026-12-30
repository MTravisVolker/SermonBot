const parts = location.pathname.split("/").filter(Boolean);
const sermonId = decodeURIComponent(parts[1] || "");
const audio = document.getElementById("audio");
const titleEl = document.getElementById("title");
const metaEl = document.getElementById("meta");
const statusEl = document.getElementById("status");
const compareEl = document.getElementById("diff-compare");
const rowsEl = document.getElementById("diff-rows");
const editorLink = document.getElementById("editor-link");
const videoActionsEl = document.getElementById("video-actions");
const pipelinePanel = document.getElementById("pipeline-panel");
const correctedPanel = document.getElementById("corrected-panel");
const correctedTranscriptEl = document.getElementById("corrected-transcript");
const deleteSelectedBtn = document.getElementById("delete-selected");
const correctedSaveStatus = document.getElementById("corrected-save-status");

let alignPayload = null;
let selectedKey = null;
let typingKey = null;
let working = null;
let sermonSource = "machine";
let selectionAnchor = null;
let selectionStart = null;
let selectionEnd = null;
let dragSelecting = false;
let dragMoved = false;
let dragStartIndex = null;
let lastDeletion = null;
let saveInFlight = false;
let saveAgain = false;
let correctedRevision = 0;

function clone(value) {
  return JSON.parse(JSON.stringify(value));
}

function allWords() {
  const words = [];
  for (const segment of (working && working.segments) || []) {
    for (const word of segment.words || []) {
      words.push(word);
    }
  }
  return words;
}

function correctedWordNodes() {
  return [...correctedTranscriptEl.querySelectorAll(".word")];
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
  for (const node of correctedWordNodes()) {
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

function setCorrectedStatus(text) {
  if (correctedSaveStatus) {
    correctedSaveStatus.textContent = text;
  }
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

function bindCorrectedWord(span, word) {
  span.addEventListener("mousedown", (event) => {
    if (event.button !== 0) {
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
    correctedTranscriptEl.classList.add("selecting");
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
    playFrom(word.start);
  });
}

function renderCorrected() {
  if (!correctedPanel || !correctedTranscriptEl) {
    return;
  }
  if (!working) {
    correctedPanel.classList.add("hidden");
    correctedTranscriptEl.replaceChildren();
    return;
  }
  correctedPanel.classList.remove("hidden");
  correctedTranscriptEl.replaceChildren();
  let wordCounter = 0;
  for (const segment of working.segments || []) {
    const p = document.createElement("p");
    p.className = "segment";
    (segment.words || []).forEach((word) => {
      const span = document.createElement("span");
      span.className = "word";
      span.dataset.index = String(wordCounter);
      span.textContent = word.word;
      if (word.edited) {
        span.classList.add("edited");
      }
      bindCorrectedWord(span, word);
      p.append(span, document.createTextNode(" "));
      wordCounter += 1;
    });
    correctedTranscriptEl.append(p);
  }
  paintSelection();
  setCorrectedStatus(sermonSource === "corrected" ? "Corrected transcript" : "Working transcript");
}

async function saveCorrected() {
  if (!working) {
    return;
  }
  if (saveInFlight) {
    saveAgain = true;
    return;
  }
  saveInFlight = true;
  const revision = correctedRevision;
  setCorrectedStatus("Saving…");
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
    if (correctedRevision !== revision) {
      saveAgain = true;
    } else {
      if (payload.working) {
        working = clone(payload.working);
      }
      sermonSource = "corrected";
      renderCorrected();
      setCorrectedStatus(`Saved ${payload.updated_at || ""}`.trim());
    }
  } finally {
    saveInFlight = false;
    if (saveAgain) {
      saveAgain = false;
      saveCorrected().catch((error) => setCorrectedStatus(`Save failed: ${error.message}`));
    }
  }
}

async function reloadWorking() {
  const response = await fetch(`/api/sermons/${encodeURIComponent(sermonId)}`);
  const payload = await response.json();
  if (!response.ok) {
    throw new Error(payload.error || "Could not load sermon");
  }
  working = clone(payload.working || payload.machine);
  sermonSource = payload.source || (payload.corrected ? "corrected" : "machine");
  selectionAnchor = null;
  lastDeletion = null;
  clearSelection();
  renderCorrected();
}

function deleteSelected() {
  if (!working) {
    return;
  }
  const range = selectedRange();
  if (!range) {
    return;
  }
  lastDeletion = clone(working);
  deleteWordsInRange(range[0], range[1]);
  correctedRevision += 1;
  clearSelection();
  renderCorrected();
  saveCorrected().catch((error) => setCorrectedStatus(`Save failed: ${error.message}`));
}

function undoDeletion() {
  if (!lastDeletion) {
    return;
  }
  working = clone(lastDeletion);
  lastDeletion = null;
  correctedRevision += 1;
  clearSelection();
  renderCorrected();
  saveCorrected().catch((error) => setCorrectedStatus(`Save failed: ${error.message}`));
}

function spanKey(block) {
  return `${block.op}:${block.first_index}:${block.second_index}`;
}

function isDisagreement(block) {
  return (block.op || "equal") !== "equal";
}

function disagreementBlocks() {
  return (alignPayload?.blocks || []).filter(isDisagreement);
}

function unresolvedBlocks() {
  return disagreementBlocks().filter((block) => !block.resolved);
}

function selectedBlock() {
  if (!selectedKey) {
    return null;
  }
  return disagreementBlocks().find((block) => spanKey(block) === selectedKey) || null;
}

function playFrom(start) {
  if (start == null || Number.isNaN(Number(start))) {
    return;
  }
  audio.currentTime = Number(start) || 0;
  audio.play().catch(() => {});
}

function splitWords(text) {
  return String(text || "")
    .split(/\s+/)
    .filter(Boolean);
}

function timedChosenWords(block, side) {
  const chosen = splitWords(block.chosen);
  if (!chosen.length) {
    return [];
  }
  const source = side === "first" ? block.first_words || [] : block.second_words || [];
  if (source.length === chosen.length) {
    return chosen.map((word, index) => ({
      word,
      start: source[index].start,
    }));
  }
  const timed = block.chosen_words || [];
  if (timed.length === chosen.length) {
    return timed;
  }
  const start = side === "first" ? block.first_start ?? block.start : block.second_start ?? block.start;
  return chosen.map((word) => ({ word, start }));
}

function wordsForSide(block, side) {
  if (block.resolved) {
    return timedChosenWords(block, side);
  }
  return side === "first" ? block.first_words || [] : block.second_words || [];
}

function makeWord(word, block, side) {
  const node = document.createElement("span");
  node.className = "diff-word";
  node.textContent = word.word || "";
  node.tabIndex = 0;
  node.addEventListener("click", (event) => {
    event.stopPropagation();
    playFrom(word.start);
    if (isDisagreement(block)) {
      selectSpan(block, { keepTyping: false });
    }
  });
  node.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      event.stopPropagation();
      node.click();
    }
  });
  return node;
}

function makeCell(block, side) {
  const op = block.op || "equal";
  const cell = document.createElement("div");
  cell.className = "diff-cell";
  const words = wordsForSide(block, side);
  const isGap =
    !block.resolved &&
    ((op === "delete" && side === "second") || (op === "insert" && side === "first"));
  if (isGap) {
    cell.classList.add("diff-cell-gap");
    cell.setAttribute("aria-hidden", "true");
    return cell;
  }
  if (block.resolved) {
    cell.classList.add("diff-cell-resolved");
  } else if (op !== "equal") {
    cell.classList.add("diff-cell-changed");
  }
  if (!words.length && block.resolved) {
    cell.classList.add("diff-cell-empty-choice");
    const empty = document.createElement("span");
    empty.className = "diff-empty-choice";
    empty.textContent = "—";
    cell.append(empty);
    return cell;
  }
  words.forEach((word) => {
    cell.append(makeWord(word, block, side), document.createTextNode(" "));
  });
  return cell;
}

function makeActions(block) {
  const actions = document.createElement("div");
  actions.className = "diff-actions";
  const firstBtn = document.createElement("button");
  firstBtn.type = "button";
  firstBtn.textContent = "Use first";
  firstBtn.addEventListener("click", () => {
    saveChoice(block, "first").catch(showError);
  });
  const secondBtn = document.createElement("button");
  secondBtn.type = "button";
  secondBtn.textContent = "Use second";
  secondBtn.addEventListener("click", () => {
    saveChoice(block, "second").catch(showError);
  });
  const typeBtn = document.createElement("button");
  typeBtn.type = "button";
  typeBtn.textContent = "Type correction";
  typeBtn.addEventListener("click", () => {
    typingKey = spanKey(block);
    renderAlign(alignPayload, { preserveSelection: true });
    const input = rowsEl.querySelector(".diff-correction-input");
    if (input) {
      input.focus();
      input.select();
    }
  });
  actions.append(firstBtn, secondBtn, typeBtn);
  if (typingKey === spanKey(block)) {
    const form = document.createElement("form");
    form.className = "diff-correction-form";
    const input = document.createElement("input");
    input.type = "text";
    input.className = "diff-correction-input";
    input.value = block.resolved ? block.chosen || "" : "";
    input.placeholder = "Corrected wording";
    input.setAttribute("aria-label", "Corrected wording");
    const saveBtn = document.createElement("button");
    saveBtn.type = "submit";
    saveBtn.textContent = "Save";
    form.append(input, saveBtn);
    form.addEventListener("submit", (event) => {
      event.preventDefault();
      saveChoice(block, "custom", input.value).catch(showError);
    });
    actions.append(form);
  }
  return actions;
}

function statusText(payload) {
  const total = payload.difference_count ?? disagreementBlocks().length;
  const remaining = payload.remaining_count ?? unresolvedBlocks().length;
  if (!((payload.blocks || []).length)) {
    return "No transcript text to compare.";
  }
  if (total === 0) {
    return "The two transcripts match.";
  }
  return `${remaining} of ${total} disagreement${total === 1 ? "" : "s"} remaining`;
}

function renderAlign(payload, options = {}) {
  alignPayload = payload;
  rowsEl.replaceChildren();
  const blocks = payload.blocks || [];
  if (!blocks.length) {
    statusEl.textContent = "No transcript text to compare.";
    compareEl.classList.add("hidden");
    return;
  }
  statusEl.textContent = statusText(payload);
  compareEl.classList.remove("hidden");
  blocks.forEach((block) => {
    const op = block.op || "equal";
    const wrap = document.createElement("div");
    wrap.className = "diff-block";
    wrap.dataset.key = spanKey(block);
    const row = document.createElement("div");
    row.className = `diff-row diff-op-${op}`;
    if (block.resolved) {
      row.classList.add("diff-row-resolved");
    }
    if (selectedKey === spanKey(block)) {
      row.classList.add("diff-row-selected");
    }
    row.append(makeCell(block, "first"), makeCell(block, "second"));
    wrap.append(row);
    if (isDisagreement(block) && selectedKey === spanKey(block)) {
      wrap.append(makeActions(block));
    }
    rowsEl.append(wrap);
  });
  if (!options.preserveSelection) {
    const selected = rowsEl.querySelector(".diff-row-selected");
    if (selected) {
      selected.scrollIntoView({ block: "nearest" });
    }
  }
}

function selectSpan(block, options = {}) {
  selectedKey = spanKey(block);
  if (!options.keepTyping) {
    typingKey = null;
  }
  renderAlign(alignPayload, { preserveSelection: true });
  const selected = rowsEl.querySelector(".diff-row-selected");
  if (selected) {
    selected.scrollIntoView({ block: "nearest" });
  }
}

function nextUnresolved(fromBlock, direction) {
  const unresolved = unresolvedBlocks();
  if (!unresolved.length) {
    selectedKey = null;
    typingKey = null;
    renderAlign(alignPayload);
    return;
  }
  if (!fromBlock) {
    selectSpan(unresolved[0]);
    return;
  }
  const keys = disagreementBlocks().map(spanKey);
  const current = keys.indexOf(spanKey(fromBlock));
  if (direction > 0) {
    const next = unresolved.find((block) => keys.indexOf(spanKey(block)) > current) || unresolved[0];
    selectSpan(next);
    return;
  }
  const previous = [...unresolved].reverse().find((block) => keys.indexOf(spanKey(block)) < current) || unresolved[unresolved.length - 1];
  selectSpan(previous);
}

async function saveChoice(block, source, text) {
  statusEl.textContent = "Saving choice…";
  const response = await fetch(`/api/sermons/${encodeURIComponent(sermonId)}/resolve`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      op: block.op,
      first_index: block.first_index,
      second_index: block.second_index,
      source,
      text: source === "custom" ? text : undefined,
    }),
  });
  const payload = await response.json();
  if (!response.ok) {
    throw new Error(payload.error || "Could not save that choice.");
  }
  typingKey = null;
  alignPayload = payload;
  reloadWorking().catch(showError);
  const remaining = unresolvedBlocks();
  const keys = disagreementBlocks().map(spanKey);
  const current = keys.indexOf(spanKey(block));
  const next = remaining.find((item) => keys.indexOf(spanKey(item)) > current) || remaining[0] || null;
  if (next) {
    selectedKey = spanKey(next);
  } else {
    selectedKey = null;
  }
  renderAlign(payload);
}

function showError(error) {
  statusEl.textContent = error.message;
}

function playSelectedSpan() {
  const block = selectedBlock();
  if (!block) {
    return;
  }
  playFrom(block.start);
}

function typingInField() {
  const active = document.activeElement;
  return Boolean(active && (active.tagName === "INPUT" || active.tagName === "TEXTAREA" || active.isContentEditable));
}

if (deleteSelectedBtn) {
  deleteSelectedBtn.addEventListener("click", deleteSelected);
}
document.addEventListener("mouseup", () => {
  dragSelecting = false;
  dragStartIndex = null;
  if (correctedTranscriptEl) {
    correctedTranscriptEl.classList.remove("selecting");
  }
});

document.addEventListener("keydown", (event) => {
  if (typingInField()) {
    return;
  }
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z") {
    event.preventDefault();
    undoDeletion();
    return;
  }
  if (event.key === "Escape" && hasSelection()) {
    event.preventDefault();
    clearSelection();
    return;
  }
  if ((event.key === "Delete" || event.key === "Backspace") && hasSelection()) {
    event.preventDefault();
    deleteSelected();
    return;
  }
  const block = selectedBlock();
  if (event.key === "1" && block) {
    event.preventDefault();
    saveChoice(block, "first").catch(showError);
    return;
  }
  if (event.key === "2" && block) {
    event.preventDefault();
    saveChoice(block, "second").catch(showError);
    return;
  }
  if ((event.key === "e" || event.key === "E") && block) {
    event.preventDefault();
    typingKey = spanKey(block);
    renderAlign(alignPayload, { preserveSelection: true });
    const input = rowsEl.querySelector(".diff-correction-input");
    if (input) {
      input.focus();
    }
    return;
  }
  if (event.key === "n" || event.key === "N") {
    event.preventDefault();
    nextUnresolved(block, 1);
    return;
  }
  if (event.key === "p" || event.key === "P") {
    event.preventDefault();
    nextUnresolved(block, -1);
    return;
  }
  if (event.key === " " && block) {
    event.preventDefault();
    playSelectedSpan();
  }
});

async function load() {
  editorLink.href = `/sermon/${encodeURIComponent(sermonId)}`;
  const sermonResponse = await fetch(`/api/sermons/${encodeURIComponent(sermonId)}`);
  const sermon = await sermonResponse.json();
  if (!sermonResponse.ok) {
    titleEl.textContent = sermon.error || "Could not load sermon";
    return;
  }
  titleEl.textContent = sermon.title || sermon.info?.title || sermonId;
  if (videoActionsEl) {
    videoActionsEl.replaceChildren(
      SermonBotActions.videoActions(
        sermon.id || sermonId,
        SermonBotActions.sermonStoredUrl(sermon),
        Boolean(sermon.folder),
      ),
    );
  }
  if (pipelinePanel) {
    pipelinePanel.replaceChildren(
      SermonBotPipeline.pipelineBlock(sermon, {
        onRunRemaining: (videoId) => {
          runRemaining(videoId).catch((error) => {
            statusEl.textContent = error.message;
          });
        },
      }),
    );
  }
  metaEl.textContent = [sermon.channel || sermon.info?.channel, sermon.upload_date || sermon.info?.upload_date, "first pass vs second pass"]
    .filter(Boolean)
    .join(" · ");
  document.title = `Differences · ${titleEl.textContent}`;
  if (sermon.has_audio) {
    audio.src = `/api/sermons/${encodeURIComponent(sermonId)}/audio`;
  }
  working = clone(sermon.working || sermon.machine);
  sermonSource = sermon.source || (sermon.corrected ? "corrected" : "machine");
  selectionAnchor = null;
  lastDeletion = null;
  clearSelection();
  renderCorrected();
  const alignResponse = await fetch(`/api/sermons/${encodeURIComponent(sermonId)}/align`);
  const payload = await alignResponse.json();
  if (!alignResponse.ok) {
    const message = payload.error || "";
    statusEl.textContent =
      message.includes("second-pass") || message.includes("second pass")
        ? "No difference list yet. Run the second transcription pass."
        : message || "Could not load transcripts for comparison.";
    compareEl.classList.add("hidden");
    return;
  }
  selectedKey = null;
  typingKey = null;
  renderAlign(payload);
}

async function runRemaining(videoId) {
  statusEl.textContent = "Running remaining steps…";
  await SermonBotPipeline.startSermonRemaining(videoId);
  const job = await SermonBotPipeline.pollPipelineJob((payload) => {
    SermonBotPipeline.renderJobPanel(payload, SermonBotPipeline.jobElements());
    statusEl.textContent = payload.message || "Working…";
  });
  await load();
  if (job.status === "error") {
    throw new Error(job.message || "Remaining steps failed.");
  }
}

load().catch((error) => {
  statusEl.textContent = error.message;
});
