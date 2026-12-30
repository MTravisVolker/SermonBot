const parts = location.pathname.split("/").filter(Boolean);
const sermonId = decodeURIComponent(parts[1] || "");
const audio = document.getElementById("audio");
const titleEl = document.getElementById("title");
const metaEl = document.getElementById("meta");
const statusEl = document.getElementById("status");
const listEl = document.getElementById("diff-list");
const editorLink = document.getElementById("editor-link");
const videoActionsEl = document.getElementById("video-actions");
const pipelinePanel = document.getElementById("pipeline-panel");

function stamp(item) {
  return item.timestamp || "no timestamp";
}

function renderDiff(payload) {
  listEl.replaceChildren();
  const differences = payload.differences || [];
  if (!differences.length) {
    statusEl.textContent = "The two transcripts match.";
    return;
  }
  statusEl.textContent = `${differences.length} difference${differences.length === 1 ? "" : "s"} to review`;
  differences.forEach((item, index) => {
    const li = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    button.className = "diff-item";
    const heading = document.createElement("strong");
    heading.textContent = `${index + 1}. ${stamp(item)} · ${item.op || "replace"}`;
    const first = document.createElement("div");
    first.textContent = `first: ${item.first || "—"}`;
    const second = document.createElement("div");
    second.textContent = `second: ${item.second || "—"}`;
    button.append(heading, first, second);
    button.addEventListener("click", () => {
      if (item.start == null) {
        return;
      }
      audio.currentTime = Number(item.start) || 0;
      audio.play().catch(() => {});
    });
    li.append(button);
    listEl.append(li);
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
  const diffResponse = await fetch(`/api/sermons/${encodeURIComponent(sermonId)}/diff`);
  const payload = await diffResponse.json();
  if (!diffResponse.ok) {
    statusEl.textContent = payload.error || "No difference list yet. Run the second transcription pass.";
    return;
  }
  renderDiff(payload);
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
