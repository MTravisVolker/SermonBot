function pipelineOf(item) {
  return (item && item.pipeline) || item || {};
}

function trimHint() {
  return "Empty start uses the beginning of the recording. Empty end uses the end of the recording.";
}

function trimLine(pipeline, start, end) {
  const startValue = start != null ? start : pipeline.start;
  const endValue = end != null ? end : pipeline.end;
  const startText = String(startValue || "").trim() || "beginning of recording";
  const endText = String(endValue || "").trim() || "end of recording";
  return `Trim: ${startText} to ${endText}. ${trimHint()}`;
}

function completedText(pipeline) {
  const steps = pipeline.completed_steps || [];
  if (!steps.length) {
    return "Completed: none yet.";
  }
  return `Completed: ${steps.join(" · ")}`;
}

function nextActionText(pipeline) {
  return pipeline.next_action || "Select this video, set trim times if needed, then run remaining steps.";
}

function pipelineBlock(item, options = {}) {
  const pipeline = pipelineOf(item);
  const wrap = document.createElement("div");
  wrap.className = "pipeline-block";
  wrap.dataset.id = pipeline.id || item.id || "";

  const completed = document.createElement("p");
  completed.className = "pipeline-completed";
  completed.textContent = completedText(pipeline);
  wrap.append(completed);

  if (options.currentStep) {
    const current = document.createElement("p");
    current.className = "pipeline-current";
    current.textContent = `Current step: ${options.currentStep}`;
    wrap.append(current);
  }

  const next = document.createElement("p");
  next.className = "pipeline-next";
  next.textContent = `Next: ${nextActionText(pipeline)}`;
  wrap.append(next);

  const trim = document.createElement("p");
  trim.className = "pipeline-trim hint";
  trim.textContent = trimLine(pipeline, options.start, options.end);
  wrap.append(trim);

  const actions = document.createElement("div");
  actions.className = "pipeline-actions";
  const videoId = pipeline.id || item.id;
  if (pipeline.needs_remaining && options.allowRemaining !== false && videoId && pipeline.downloaded) {
    const run = document.createElement("button");
    run.type = "button";
    run.className = "run-remaining";
    run.textContent = "Run remaining steps";
    run.addEventListener("click", (event) => {
      event.preventDefault();
      event.stopPropagation();
      if (typeof options.onRunRemaining === "function") {
        options.onRunRemaining(videoId, run);
      }
    });
    actions.append(run);
  }
  if (pipeline.review_ready && videoId) {
    const diff = document.createElement("a");
    diff.className = "button-link open-diff";
    diff.href = `/sermon/${encodeURIComponent(videoId)}/diff`;
    diff.textContent = "Open pass differences";
    const edit = document.createElement("a");
    edit.className = "button-link correct-transcript";
    edit.href = `/sermon/${encodeURIComponent(videoId)}`;
    edit.textContent = "Correct the transcript";
    actions.append(diff, edit);
  }
  if (actions.childNodes.length) {
    wrap.append(actions);
  }
  return wrap;
}

function honestJobProgress(progress) {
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

function renderJobPanel(payload, elements) {
  const jobPanel = elements.panel;
  const jobStep = elements.step;
  const jobProgress = elements.progress;
  const jobProgressBar = elements.bar;
  const jobProgressLabel = elements.label;
  const jobLog = elements.log;
  if (!jobPanel) {
    return;
  }
  const running = payload.status === "running";
  const hasMessages = Boolean((payload.messages || []).length || payload.message);
  if (!running && !hasMessages) {
    jobPanel.classList.add("hidden");
    return payload;
  }
  jobPanel.classList.remove("hidden");
  const head = [payload.step, payload.title].filter(Boolean).join(" · ");
  const message = payload.message || "";
  if (head && message && message !== head && !message.startsWith(`${payload.step}:`)) {
    jobStep.textContent = `${head} · ${message}`;
  } else {
    jobStep.textContent = message || head || payload.status || "";
  }
  markCurrentVideoStep(payload);
  const progress = honestJobProgress(payload.progress);
  const showProgress = progress && (payload.kind === "download" || payload.kind === "remaining");
  if (showProgress) {
    jobProgress.classList.remove("hidden");
    const percent = Math.round((progress.done / progress.total) * 100);
    jobProgressBar.style.width = `${percent}%`;
    jobProgressLabel.textContent = `${progress.done} of ${progress.total} selected videos finished`;
  } else if (jobProgress) {
    jobProgress.classList.add("hidden");
    if (jobProgressBar) {
      jobProgressBar.style.width = "0%";
    }
    if (jobProgressLabel) {
      jobProgressLabel.textContent = "";
    }
  }
  if (jobLog) {
    jobLog.replaceChildren();
    for (const line of payload.messages || []) {
      const item = document.createElement("li");
      item.textContent = line;
      jobLog.append(item);
    }
  }
  return payload;
}

function waitMs(ms) {
  return new Promise((resolve) => {
    window.setTimeout(resolve, ms);
  });
}

async function readJsonResponse(response) {
  const payload = await response.json();
  if (!response.ok) {
    throw new Error(payload.error || `Request failed (${response.status})`);
  }
  return payload;
}

async function pollPipelineJob(onUpdate) {
  while (true) {
    const response = await fetch("/api/pipeline/status");
    const payload = await readJsonResponse(response);
    if (typeof onUpdate === "function") {
      onUpdate(payload);
    }
    if (payload.status !== "running") {
      return payload;
    }
    await waitMs(400);
  }
}

async function startSermonRemaining(videoId) {
  const response = await fetch(`/api/sermons/${encodeURIComponent(videoId)}/remaining`, {
    method: "POST",
  });
  return readJsonResponse(response);
}

function markCurrentVideoStep(job) {
  for (const block of document.querySelectorAll(".pipeline-block")) {
    const existing = block.querySelector(".pipeline-current");
    if (existing) {
      existing.remove();
    }
    if (job.status === "running" && job.video_id && block.dataset.id === job.video_id && job.step) {
      const current = document.createElement("p");
      current.className = "pipeline-current";
      current.textContent = `Current step: ${job.step}`;
      const completed = block.querySelector(".pipeline-completed");
      if (completed) {
        completed.after(current);
      } else {
        block.prepend(current);
      }
    }
  }
}

function jobElements() {
  return {
    panel: document.getElementById("job-panel"),
    step: document.getElementById("job-step"),
    progress: document.getElementById("job-progress"),
    bar: document.getElementById("job-progress-bar"),
    label: document.getElementById("job-progress-label"),
    log: document.getElementById("job-log"),
  };
}

window.SermonBotPipeline = {
  pipelineOf,
  trimHint,
  trimLine,
  completedText,
  nextActionText,
  pipelineBlock,
  renderJobPanel,
  markCurrentVideoStep,
  pollPipelineJob,
  startSermonRemaining,
  readJsonResponse,
  jobElements,
};
