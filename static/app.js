// ── State ──
let currentMode = "auto";
let currentView = "query";

// ── Elements ──
const queryInput = document.getElementById("query-input");
const querySubmit = document.getElementById("query-submit");
const responseArea = document.getElementById("response-area");
const responseContent = document.getElementById("response-content");
const responseSources = document.getElementById("response-sources");
const sourcesList = document.getElementById("sources-list");
const responseMode = document.getElementById("response-mode");
const responseAgents = document.getElementById("response-agents");
const responseTime = document.getElementById("response-time");
const uploadZone = document.getElementById("upload-zone");
const fileInput = document.getElementById("file-input");
const uploadResults = document.getElementById("upload-results");
const documentsList = document.getElementById("documents-list");

// ── Navigation ──
document.querySelectorAll(".nav-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");

    const view = btn.dataset.view;
    document.querySelectorAll(".view").forEach((v) => v.classList.remove("active"));
    document.getElementById(`view-${view}`).classList.add("active");
    currentView = view;

    if (view === "documents") loadDocuments();
  });
});

// ── Mode selector ──
document.querySelectorAll(".mode-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".mode-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    currentMode = btn.dataset.mode;
  });
});

// ── Auto-resize textarea ──
queryInput.addEventListener("input", () => {
  queryInput.style.height = "auto";
  queryInput.style.height = Math.min(queryInput.scrollHeight, 160) + "px";
});

// ── Submit query ──
queryInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    submitQuery();
  }
});

querySubmit.addEventListener("click", submitQuery);

async function submitQuery() {
  const query = queryInput.value.trim();
  if (!query) return;

  setLoading(true);
  responseArea.classList.add("hidden");

  try {
    const endpoint =
      currentMode === "analyze"
        ? "/analyze/compare"
        : currentMode === "report"
        ? "/analyze/report"
        : "/query/";

    let body;
    if (currentMode === "report") {
      body = JSON.stringify({ topic: query });
    } else if (currentMode === "analyze") {
      body = JSON.stringify({ query });
    } else {
      body = JSON.stringify({ query, mode: currentMode });
    }

    const res = await fetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body,
    });

    const data = await res.json();

    if (!res.ok) {
      showError(data.detail || "Something went wrong.");
      return;
    }

    displayResponse(data);
  } catch (err) {
    showError("Could not connect to the server.");
  } finally {
    setLoading(false);
  }
}

function displayResponse(data) {
  responseArea.classList.remove("hidden");

  // Meta
  const answer = data.answer || data.report_markdown || "";
  const agents = data.agent_trace || [];
  const time = data.processing_time_seconds;
  const sources = data.sources || [];

  responseMode.textContent = currentMode;
  responseAgents.textContent = agents.length ? agents.join(" → ") : "";
  responseTime.textContent = time ? `${time.toFixed(1)}s` : "";

  // Content — render markdown-like formatting
  responseContent.innerHTML = renderMarkdown(answer);

  // Sources
  if (sources.length > 0) {
    responseSources.classList.remove("hidden");
    sourcesList.innerHTML = sources
      .map(
        (s) =>
          `<span class="source-chip">${s.file}${
            s.page ? ` p.${s.page}` : ""
          } <span class="source-score">${(s.relevance_score * 100).toFixed(0)}%</span></span>`
      )
      .join("");
  } else {
    responseSources.classList.add("hidden");
  }
}

function renderMarkdown(text) {
  if (!text) return "<p>No response.</p>";

  return text
    // Headers
    .replace(/^### (.+)$/gm, "<h3>$1</h3>")
    .replace(/^## (.+)$/gm, "<h2>$1</h2>")
    .replace(/^# (.+)$/gm, "<h1>$1</h1>")
    // Bold
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    // Italic
    .replace(/\*(.+?)\*/g, "<em>$1</em>")
    // Inline code
    .replace(/`(.+?)`/g, "<code>$1</code>")
    // Unordered lists
    .replace(/^[-*] (.+)$/gm, "<li>$1</li>")
    // Numbered lists
    .replace(/^\d+\. (.+)$/gm, "<li>$1</li>")
    // Wrap consecutive <li> in <ul>
    .replace(/((?:<li>.*<\/li>\n?)+)/g, "<ul>$1</ul>")
    // Paragraphs (double newline)
    .replace(/\n\n/g, "</p><p>")
    // Single newlines within paragraphs
    .replace(/\n/g, "<br>")
    // Wrap in paragraph
    .replace(/^(.+)/, "<p>$1</p>");
}

function showError(message) {
  responseArea.classList.remove("hidden");
  responseMode.textContent = "error";
  responseMode.style.background = "#fff0f0";
  responseMode.style.color = "#ff3b30";
  responseAgents.textContent = "";
  responseTime.textContent = "";
  responseContent.innerHTML = `<p>${message}</p>`;
  responseSources.classList.add("hidden");

  // Reset style after a moment
  setTimeout(() => {
    responseMode.style.background = "";
    responseMode.style.color = "";
  }, 5000);
}

function setLoading(loading) {
  const btnText = querySubmit.querySelector(".btn-text");
  const btnLoader = querySubmit.querySelector(".btn-loader");

  if (loading) {
    btnText.textContent = "";
    btnLoader.classList.remove("hidden");
    querySubmit.disabled = true;
  } else {
    btnText.textContent = "Send";
    btnLoader.classList.add("hidden");
    querySubmit.disabled = false;
  }
}

// ── File Upload ──
uploadZone.addEventListener("click", () => fileInput.click());

uploadZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  uploadZone.classList.add("dragover");
});

uploadZone.addEventListener("dragleave", () => {
  uploadZone.classList.remove("dragover");
});

uploadZone.addEventListener("drop", (e) => {
  e.preventDefault();
  uploadZone.classList.remove("dragover");
  handleFiles(e.dataTransfer.files);
});

fileInput.addEventListener("change", () => {
  handleFiles(fileInput.files);
  fileInput.value = "";
});

async function handleFiles(files) {
  for (const file of files) {
    await uploadFile(file);
  }
}

async function uploadFile(file) {
  const item = document.createElement("div");
  item.className = "upload-result-item";
  item.innerHTML = `
    <span class="filename">${file.name}</span>
    <span class="status" style="color: var(--text-tertiary)">Uploading...</span>
  `;
  uploadResults.prepend(item);

  try {
    const formData = new FormData();
    formData.append("file", file);

    const res = await fetch("/documents/upload", {
      method: "POST",
      body: formData,
    });

    const data = await res.json();

    if (data.status === "success") {
      item.innerHTML = `
        <span class="filename">${data.filename}</span>
        <span class="chunks">${data.num_chunks} chunks · ${data.processing_time_seconds.toFixed(1)}s</span>
        <span class="status success">Done</span>
      `;
    } else {
      item.innerHTML = `
        <span class="filename">${file.name}</span>
        <span class="status error">${data.error || "Failed"}</span>
      `;
    }
  } catch (err) {
    item.innerHTML = `
      <span class="filename">${file.name}</span>
      <span class="status error">Connection error</span>
    `;
  }
}

// ── Documents List ──
async function loadDocuments() {
  documentsList.innerHTML = '<div class="skeleton"></div>';

  try {
    const res = await fetch("/documents/");
    const docs = await res.json();

    if (docs.length === 0) {
      documentsList.innerHTML = `
        <div class="empty-state">
          <p>No documents yet.</p>
          <p class="hint">Upload documents to get started.</p>
        </div>
      `;
      return;
    }

    documentsList.innerHTML = docs
      .map(
        (doc) => `
        <div class="document-card">
          <div class="doc-info">
            <span class="doc-name">${doc.source}</span>
            <span class="doc-meta">${doc.num_chunks} chunks</span>
          </div>
          <span class="doc-type">${doc.file_type}</span>
        </div>
      `
      )
      .join("");
  } catch (err) {
    documentsList.innerHTML = `
      <div class="empty-state">
        <p>Could not load documents.</p>
        <p class="hint">Make sure the server is running.</p>
      </div>
    `;
  }
}
