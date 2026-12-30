function youtubeWatchUrl(videoId, storedUrl) {
  const url = String(storedUrl || "").trim();
  if (url) {
    return url;
  }
  return `https://www.youtube.com/watch?v=${encodeURIComponent(videoId)}`;
}

function showActionError(message) {
  const pageError = document.getElementById("page-error");
  if (pageError) {
    pageError.textContent = message;
    pageError.classList.remove("hidden");
  }
  const status = document.getElementById("status") || document.getElementById("save-status");
  if (status) {
    status.textContent = message;
  }
}

function youtubeLink(videoId, storedUrl) {
  const link = document.createElement("a");
  link.className = "button-link youtube-link";
  link.href = youtubeWatchUrl(videoId, storedUrl);
  link.target = "_blank";
  link.rel = "noopener noreferrer";
  link.textContent = "YouTube";
  return link;
}

function findInFolderButton(videoId) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "find-in-folder";
  button.textContent = "Find in Folder";
  button.addEventListener("click", async (event) => {
    event.preventDefault();
    event.stopPropagation();
    try {
      const response = await fetch(`/api/sermons/${encodeURIComponent(videoId)}/reveal`, {
        method: "POST",
      });
      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.error || "Could not open the sermon folder.");
      }
    } catch (error) {
      showActionError(error.message || "Could not open the sermon folder.");
    }
  });
  return button;
}

function videoActions(videoId, storedUrl, hasFolder) {
  const wrap = document.createElement("div");
  wrap.className = "video-actions";
  wrap.append(youtubeLink(videoId, storedUrl));
  if (hasFolder) {
    wrap.append(findInFolderButton(videoId));
  }
  return wrap;
}

function sermonStoredUrl(payload) {
  return payload?.url || payload?.catalog?.url || payload?.info?.url || "";
}

window.SermonBotActions = {
  youtubeWatchUrl,
  youtubeLink,
  findInFolderButton,
  videoActions,
  sermonStoredUrl,
  showActionError,
};
