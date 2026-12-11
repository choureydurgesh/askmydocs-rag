// Document Chat front end: upload, document list, and a streaming chat.
"use strict";

const $ = (id) => document.getElementById(id);
const state = {
  documents: [],
  selected: new Set(),   // doc_ids ticked to scope the chat; empty = all
  history: [],           // [{role, content}] sent with each question
  controller: null,      // AbortController for the running answer
};

// ---------- helpers ----------

function escapeHtml(text) {
  return text.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}

function formatBytes(n) {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(0)} KB`;
  return `${(n / 1024 / 1024).toFixed(1)} MB`;
}

// Minimal, safe Markdown: paragraphs, bullet/numbered lists, **bold**, *italic*, `code`, and [n] citations.
function renderMarkdown(text, sourceCount) {
  const inline = (s) => escapeHtml(s)
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>")
    .replace(/\[(\d{1,2})\]/g, (m, n) =>
      Number(n) >= 1 && Number(n) <= sourceCount ? `<button class="cite" data-n="${n}" type="button">${n}</button>` : m);

  const html = [];
  let list = null;
  const closeList = () => { if (list) { html.push(`</${list}>`); list = null; } };
  let para = [];
  const flushPara = () => { if (para.length) { html.push(`<p>${para.map(inline).join("<br>")}</p>`); para = []; } };

  for (const raw of text.split("\n")) {
    const line = raw.trimEnd();
    const bullet = line.match(/^\s*[-*•]\s+(.*)$/);
    const numbered = line.match(/^\s*\d+[.)]\s+(.*)$/);
    if (bullet || numbered) {
      flushPara();
      const kind = bullet ? "ul" : "ol";
      if (list !== kind) { closeList(); html.push(`<${kind}>`); list = kind; }
      html.push(`<li>${inline((bullet || numbered)[1])}</li>`);
    } else if (!line.trim()) {
      flushPara(); closeList();
    } else {
      closeList();
      para.push(line.replace(/^#{1,6}\s+/, ""));
    }
  }
  flushPara(); closeList();
  return html.join("");
}

async function api(path, options = {}) {
  const response = await fetch(path, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok && !body.results) throw new Error(body.detail || `Request failed (${response.status})`);
  return body;
}

// ---------- status ----------

async function loadStatus() {
  const el = $("status");
  try {
    const health = await api("/health");
    $("formats").textContent = `${health.supported_extensions.join(" ")} · up to ${health.max_upload_mb} MB`;
    $("file-input").accept = health.supported_extensions.join(",");
    const o = health.ollama;
    if (!o.reachable) {
      el.className = "status bad"; el.textContent = "Ollama offline";
      el.title = "Start Ollama with `ollama serve`.";
    } else if (o.missing_models.length) {
      el.className = "status warn"; el.textContent = "Model missing";
      el.title = o.missing_models.map((m) => `ollama pull ${m}`).join("\n");
    } else {
      el.className = "status ok"; el.textContent = health.chat_model;
      el.title = `Chat: ${health.chat_model}\nEmbeddings: ${health.embed_model}`;
    }
  } catch {
    el.className = "status bad"; el.textContent = "Server offline";
  }
}

// ---------- documents ----------

async function loadDocuments() {
  state.documents = await api("/api/documents");
  const ids = new Set(state.documents.map((d) => d.doc_id));
  for (const id of [...state.selected]) if (!ids.has(id)) state.selected.delete(id);
  renderDocuments();
}

function renderDocuments() {
  const list = $("doc-list");
  list.replaceChildren();
  for (const doc of state.documents) {
    const item = $("doc-item").content.firstElementChild.cloneNode(true);
    item.querySelector(".doc-name").textContent = doc.filename;
    item.querySelector(".doc-name").title = doc.filename;
    item.querySelector(".doc-meta").textContent = `${doc.chunks} chunks · ${formatBytes(doc.size_bytes)}`;
    const box = item.querySelector("input");
    box.checked = state.selected.has(doc.doc_id);
    box.addEventListener("change", () => {
      box.checked ? state.selected.add(doc.doc_id) : state.selected.delete(doc.doc_id);
      renderScope();
    });
    item.querySelector("a").href = `/api/documents/${doc.doc_id}/file`;
    item.querySelector("button").addEventListener("click", () => deleteDocument(doc));
    list.append(item);
  }
  $("doc-count").textContent = state.documents.length ? `(${state.documents.length})` : "";
  $("doc-empty").hidden = state.documents.length > 0;
  $("scope-hint").hidden = state.documents.length < 2;
  $("select-all").hidden = state.selected.size === 0;
  renderScope();
}

function renderScope() {
  const n = state.selected.size;
  $("scope").textContent = n === 0 ? "Searching all documents" : `Searching ${n} selected document${n > 1 ? "s" : ""}`;
  $("select-all").hidden = n === 0;
}

async function deleteDocument(doc) {
  await api(`/api/documents/${doc.doc_id}`, { method: "DELETE" });
  state.selected.delete(doc.doc_id);
  await loadDocuments();
}

async function uploadFiles(files) {
  if (!files.length) return;
  const uploads = $("uploads");
  const rows = new Map();
  const form = new FormData();
  for (const file of files) {
    form.append("files", file);
    const li = document.createElement("li");
    li.textContent = `Reading ${file.name}…`;
    uploads.prepend(li);
    rows.set(file.name, li);
  }
  try {
    const { results } = await api("/api/documents", { method: "POST", body: form });
    for (const r of results) {
      const li = rows.get(r.filename) || uploads.appendChild(document.createElement("li"));
      if (r.ok) {
        const verb = { added: "Added", replaced: "Updated", unchanged: "Already up to date:" }[r.document.status] || "Added";
        li.className = "done";
        li.textContent = `${verb} ${r.document.filename} (${r.document.chunks} chunks)`;
        setTimeout(() => li.remove(), 6000);
      } else {
        li.className = "error";
        li.textContent = r.error;
      }
    }
  } catch (err) {
    for (const li of rows.values()) { li.className = "error"; li.textContent = err.message; }
  }
  await loadDocuments();
}

// ---------- chat ----------

function addMessage(role) {
  $("welcome")?.remove();
  const msg = document.createElement("div");
  msg.className = `msg ${role}`;
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  msg.append(bubble);
  $("messages").append(msg);
  return { msg, bubble };
}

function scrollToBottom() {
  const box = $("messages");
  box.scrollTop = box.scrollHeight;
}

function renderSources(msg, sources) {
  if (!sources.length) return;
  const details = document.createElement("details");
  details.className = "sources";
  const summary = document.createElement("summary");
  const files = new Set(sources.map((s) => s.filename));
  summary.textContent = `${sources.length} source${sources.length > 1 ? "s" : ""} from ${[...files].join(", ")}`;
  details.append(summary);
  sources.forEach((s, i) => {
    const div = document.createElement("div");
    div.className = "source";
    div.dataset.n = i + 1;
    const head = document.createElement("div");
    head.className = "source-head";
    head.textContent = `[${i + 1}] ${s.filename}${s.location ? ` · ${s.location}` : ""}`;
    const body = document.createElement("div");
    body.className = "source-text";
    body.textContent = s.text;
    div.append(head, body);
    details.append(div);
  });
  msg.append(details);
  msg.addEventListener("click", (e) => {
    const cite = e.target.closest(".cite");
    if (!cite) return;
    details.open = true;
    const target = details.querySelector(`.source[data-n="${cite.dataset.n}"]`);
    target.scrollIntoView({ behavior: "smooth", block: "nearest" });
    target.classList.add("flash");
    setTimeout(() => target.classList.remove("flash"), 1200);
  });
}

function setBusy(busy) {
  $("send").disabled = busy;
  $("stop").hidden = !busy;
}

async function ask(question) {
  addMessage("user").bubble.textContent = question;
  const { msg, bubble } = addMessage("assistant");
  bubble.classList.add("cursor");
  scrollToBottom();
  setBusy(true);

  let answer = "";
  let sources = [];
  let failed = false;
  state.controller = new AbortController();
  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        history: state.history,
        doc_ids: state.selected.size ? [...state.selected] : null,
        stream: true,
      }),
      signal: state.controller.signal,
    });
    if (!response.ok) {
      const body = await response.json().catch(() => ({}));
      throw new Error(typeof body.detail === "string" ? body.detail : `Request failed (${response.status})`);
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop();
      for (const line of lines) {
        if (!line.trim()) continue;
        const event = JSON.parse(line);
        if (event.type === "sources") sources = event.sources;
        else if (event.type === "token") {
          answer += event.text;
          bubble.innerHTML = renderMarkdown(answer, sources.length);
          scrollToBottom();
        } else if (event.type === "error") throw new Error(event.message);
      }
    }
  } catch (err) {
    if (err.name !== "AbortError") {
      failed = true;
      bubble.classList.add("error");
      bubble.textContent = answer ? `${answer}\n\n${err.message}` : err.message;
    }
  } finally {
    bubble.classList.remove("cursor");
    setBusy(false);
    state.controller = null;
  }

  if (!failed) {
    bubble.innerHTML = renderMarkdown(answer || "(stopped)", sources.length);
    renderSources(msg, sources);
    if (answer) state.history.push({ role: "user", content: question }, { role: "assistant", content: answer });
  }
  scrollToBottom();
}

// ---------- wiring ----------

function init() {
  const dropzone = $("dropzone");
  $("file-input").addEventListener("change", (e) => { uploadFiles([...e.target.files]); e.target.value = ""; });
  for (const type of ["dragenter", "dragover"]) {
    dropzone.addEventListener(type, (e) => { e.preventDefault(); dropzone.classList.add("over"); });
  }
  for (const type of ["dragleave", "drop"]) {
    dropzone.addEventListener(type, (e) => { e.preventDefault(); dropzone.classList.remove("over"); });
  }
  dropzone.addEventListener("drop", (e) => uploadFiles([...e.dataTransfer.files]));
  // Dropping a file anywhere else should not navigate away from the page.
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", (e) => e.preventDefault());

  $("select-all").addEventListener("click", () => { state.selected.clear(); renderDocuments(); });

  const input = $("question");
  input.addEventListener("input", () => { input.style.height = "auto"; input.style.height = `${input.scrollHeight}px`; });
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); $("composer").requestSubmit(); }
  });
  $("composer").addEventListener("submit", (e) => {
    e.preventDefault();
    const question = input.value.trim();
    if (!question || state.controller) return;
    input.value = ""; input.style.height = "auto";
    ask(question);
  });
  $("stop").addEventListener("click", () => state.controller?.abort());
  $("new-chat").addEventListener("click", () => {
    state.controller?.abort();
    state.history = [];
    $("messages").innerHTML = '<div id="welcome" class="welcome"><h2>New chat</h2><p>Ask a question about your documents.</p></div>';
    input.focus();
  });

  loadStatus();
  loadDocuments().catch(() => {});
  setInterval(loadStatus, 30000);
}

init();
