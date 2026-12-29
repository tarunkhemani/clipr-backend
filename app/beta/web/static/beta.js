const el = id => document.getElementById(id);
const active = state => state === "queued" || state === "running";
const historyKey = "clipr.beta.pending";
let currentId = "";
let currentRevision;
let readVersion = 0;
let timer;

async function request(path, method = "GET", data) {
  const headers = method === "GET" ? {} : { "X-Clipr-Request": "1" };
  if (data) headers["Content-Type"] = "application/json";
  const response = await fetch(path, { method, headers, body: data ? JSON.stringify(data) : undefined,
    credentials: "same-origin", cache: "no-store", signal: AbortSignal.timeout(30000) });
  const body = await response.json();
  if (!response.ok) {
    const error = new Error(body.error?.message || (typeof body.detail === "string" ? body.detail : "The request could not be completed."));
    error.status = response.status;
    throw error;
  }
  return body;
}

function newRequest(input) {
  let previous;
  try { previous = JSON.parse(sessionStorage.getItem(historyKey)); } catch {}
  if (previous && JSON.stringify(previous.input) === JSON.stringify(input)) return previous;
  const intent = { input, id: crypto.randomUUID().replaceAll("-", "") };
  sessionStorage.setItem(historyKey, JSON.stringify(intent));
  return intent;
}

function show(job) {
  currentRevision = job.revision;
  el("result").hidden = false;
  el("status").textContent = job.message;
  el("progress").hidden = !active(job.state);
  el("progress").value = job.progress;
  el("cancel").hidden = !active(job.state);
  el("reconnect").hidden = true;
  for (const clip of job.clips) {
    const previous = el("clips").querySelector(`[data-number="${clip.number}"]`);
    const version = JSON.stringify(clip);
    if (previous?.dataset.version === version) continue;
    const card = document.createElement("article");
    card.dataset.number = clip.number;
    card.dataset.version = version;
    const title = document.createElement("h3");
    title.textContent = clip.title || `Clip ${clip.number}`;
    const video = document.createElement("video");
    video.controls = true;
    video.playsInline = true;
    video.preload = "metadata";
    video.setAttribute("aria-label", title.textContent);
    video.src = clip.url;
    const download = document.createElement("a");
    download.className = "download";
    download.href = clip.url + "?download=true";
    download.download = `clipr-${clip.number}.mp4`;
    download.textContent = clip.layout_state === "ready" ? "Download MP4" : "Download original MP4";
    card.append(title, video, download);
    const layout = document.createElement("button");
    layout.type = "button";
    layout.className = "secondary";
    layout.textContent = clip.include_gameplay ? "Remove looping gameplay" : "Add looping gameplay";
    layout.onclick = () => changeOptions(clip.number, { include_gameplay: !clip.include_gameplay }, layout);
    const captions = document.createElement("button");
    captions.type = "button";
    captions.className = "secondary";
    captions.textContent = clip.include_captions ? "Remove captions" : "Add captions";
    captions.onclick = () => changeOptions(clip.number, { include_captions: !clip.include_captions }, captions);
    if (clip.editable) card.append(layout, captions);
    if (clip.layout_state !== "ready") {
      const note = document.createElement("p");
      note.setAttribute("role", "status");
      const pending = active(clip.layout_state);
      note.textContent = pending ? "Preparing your edited MP4. The player currently shows the original." : "The edited MP4 is not ready.";
      card.insertBefore(note, video);
      if (!pending) {
        const retry = document.createElement("button");
        retry.type = "button";
        retry.textContent = "Retry export";
        retry.onclick = () => changeOptions(clip.number, { include_captions: clip.include_captions }, retry);
        card.append(retry);
      }
    }
    if (clip.draft) {
      const note = document.createElement("small");
      note.textContent = "Transcript draft";
      card.append(note);
    }
    if (previous) previous.replaceWith(card);
    else el("clips").append(card);
  }
}

async function changeOptions(number, options, button) {
  const id = currentId;
  button.disabled = true;
  try {
    await request(`/api/clips/${id}/files/${number}/layout`, "POST",
      { ...options, expected_revision: currentRevision });
    el("form-error").textContent = "";
  } catch (error) {
    if (currentId === id) report(error);
  } finally {
    if (currentId === id) await poll(id);
    button.disabled = false;
  }
}

async function refreshList() {
  const jobs = await request("/api/clips");
  el("history").replaceChildren(...jobs.map(job => {
    const row = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = `${job.url} · ${job.layout === "arcade" ? "With gameplay" : "Clip only"} · ${job.state}`;
    button.onclick = () => openJob(job.id);
    row.append(button);
    return row;
  }));
  el("recent").hidden = !jobs.length;
}

async function poll(id) {
  clearTimeout(timer);
  const version = ++readVersion;
  try {
    const job = await request("/api/clips/" + id);
    if (id !== currentId || readVersion !== version) return;
    show(job);
    if (active(job.state) || job.clips.some(clip => active(clip.layout_state))) timer = setTimeout(() => poll(id), 4000);
    else refreshList().catch(report);
  } catch (error) {
    if (id !== currentId || readVersion !== version) return;
    el("result").hidden = false;
    el("progress").hidden = el("cancel").hidden = true;
    el("status").textContent = error.message;
    el("reconnect").hidden = false;
  }
}

function openJob(id) {
  clearTimeout(timer);
  currentId = id;
  history.replaceState(null, "", "#" + id);
  el("result").hidden = false;
  el("clips").replaceChildren();
  el("status").textContent = "Loading your clips…";
  el("result-title").focus();
  poll(id);
}

const report = error => { el("form-error").textContent = error.message; };
el("reconnect").onclick = () => openJob(currentId);
el("cancel").onclick = async () => {
  const id = currentId;
  try {
    await request("/api/clips/" + id + "/cancel", "POST");
    if (currentId === id) openJob(id);
  } catch (error) { report(error); }
};
el("create").addEventListener("change", () => {
  el("game-options").hidden = !el("with-gameplay").checked;
});
el("create").onsubmit = async event => {
  event.preventDefault();
  el("form-error").textContent = "";
  const input = { youtube_url: el("url").value.trim(), include_gameplay: el("with-gameplay").checked,
    include_captions: el("with-captions").checked,
    max_clips: Number(el("count").value) };
  if (input.include_gameplay) input.gameplay = el("create").elements.game.value;
  if (el("min").value) input.min_duration_seconds = Number(el("min").value);
  if (el("max").value) input.max_duration_seconds = Number(el("max").value);
  if (el("audience").value.trim()) input.audience = el("audience").value.trim();
  if (input.min_duration_seconds > input.max_duration_seconds) {
    report(new Error("Minimum length must be at or below maximum length.")); return;
  }
  el("submit").disabled = true;
  try {
    const { id } = newRequest(input);
    const job = await request("/api/clips", "POST", { ...input, submission_id: id });
    sessionStorage.removeItem(historyKey);
    openJob(job.id);
    await refreshList();
  } catch (error) { report(error); }
  finally { el("submit").disabled = false; }
};
refreshList().catch(report);
if (/^#[a-f0-9]{32}$/.test(location.hash)) openJob(location.hash.slice(1));
