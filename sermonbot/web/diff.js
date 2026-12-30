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

function makeCell(text, op, side) {
  const cell = document.createElement("div");
  cell.className = "diff-cell";
  const isGap =
    (op === "delete" && side === "second") || (op === "insert" && side === "first");
  if (isGap) {
    cell.classList.add("diff-cell-gap");
    cell.setAttribute("aria-hidden", "true");
    return cell;
  }
  if (op !== "equal") {
    cell.classList.add("diff-cell-changed");
  }
  cell.textContent = text || "";
  return cell;
}

function renderAlign(payload) {
  rowsEl.replaceChildren();
  const blocks = payload.blocks || [];
  const differenceCount = payload.difference_count ?? 0;
  if (!blocks.length) {
    statusEl.textContent = "No transcript text to compare.";
    compareEl.classList.add("hidden");
    return;
  }
  if (differenceCount === 0) {
    statusEl.textContent = "The two transcripts match.";
  } else {
    statusEl.textContent = `${differenceCount} disagreement${differenceCount === 1 ? "" : "s"} highlighted`;
  }
  compareEl.classList.remove("hidden");
  blocks.forEach((block) => {
    const op = block.op || "equal";
    const row = document.createElement("div");
    row.className = `diff-row diff-op-${op}`;
    row.append(
      makeCell(block.first, op, "first"),
      makeCell(block.second, op, "second"),
    );
    rowsEl.append(row);
  });
}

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
