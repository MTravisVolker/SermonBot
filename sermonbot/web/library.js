const statusEl = document.getElementById("status");
const resultsEl = document.getElementById("results");
const searchEl = document.getElementById("search");
const form = document.getElementById("search-form");

function sermonItem(sermon) {
  const li = document.createElement("li");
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
    return;
  }
  statusEl.textContent = `${sermons.length} sermon${sermons.length === 1 ? "" : "s"}`;
  for (const sermon of sermons) {
    resultsEl.append(sermonItem(sermon));
  }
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
