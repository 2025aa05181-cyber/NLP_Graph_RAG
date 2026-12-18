const get = id => document.getElementById(id);
const node = (tag, text, className) => {
  const item = document.createElement(tag);
  if (text !== undefined) item.textContent = text;
  if (className) item.className = className;
  return item;
};
const titles = {vector: "Vector-only RAG", graph: "Graph RAG"};
let lastResponse;

async function api(url, options) {
  const response = await fetch(url, options);
  if (response.status === 413) throw new Error("The upload exceeds the 80 MiB batch limit.");
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || "Request failed.");
  return payload;
}

async function refreshCorpus() {
  const stats = await api("/api/stats");
  get("counts").textContent = `${stats.documents.length} files · ${stats.chunks} chunks · ${stats.nodes} entities · ${stats.edges} edges`;
  get("documents").replaceChildren(...stats.documents.map(doc => {
    const item = node("li", doc.name);
    item.append(node("small", `${doc.chunks} chunk${doc.chunks === 1 ? "" : "s"}`));
    return item;
  }));
}

async function indexFiles(url, body) {
  const status = get("ingest-status");
  const output = get("ingest-results");
  const controls = [...get("ingest-form").querySelectorAll("button,input")];
  controls.forEach(control => control.disabled = true);
  output.replaceChildren();
  status.textContent = "Starting ingestion…";
  try {
    const {job} = await api(url, {method: "POST", body});
    let payload;
    do {
      payload = await api(`/api/jobs/${job}`);
      status.textContent = payload.message;
      output.replaceChildren(...payload.files.map(file => {
        const detail = file.message || (file.chunks ? `${file.chunks} chunks · ${file.supported_assertions} supported assertions` : "");
        const item = node("li", `${file.file} · ${file.status}`);
        if (detail) item.append(node("small", detail));
        return item;
      }));
      if (payload.status === "running") await new Promise(resolve => setTimeout(resolve, 1000));
    } while (payload.status === "running");
    await refreshCorpus();
  } catch (error) {
    status.textContent = error.message;
  } finally {
    controls.forEach(control => control.disabled = false);
  }
}

function renderResult(kind, data) {
  const card = node("article", undefined, "result");
  const heading = node("div", undefined, "result-heading");
  heading.append(node("h3", titles[kind]), node("small", `${data.retrieval_ms} ms retrieval`));
  card.append(heading, node("p", data.answer || "Answer generation unavailable.", "answer"));
  if (data.notice) card.append(node("p", data.notice, "notice"));
  if (kind === "graph") {
    card.append(node("h4", "Retrieved paths and triples"));
    if (!data.paths.length) card.append(node("p", "No connected path was retrieved.", "muted"));
    for (const path of data.paths) {
      const detail = node("details", undefined, "path");
      detail.open = true;
      detail.append(node("summary", path.nodes.join(" · ")));
      const steps = node("ol");
      for (const step of path.steps) {
        const item = node("li", `${step.subject} —[${step.predicate}]→ ${step.object} [${step.citation}]`);
        item.append(node("small", step.quote));
        steps.append(item);
      }
      detail.append(steps);
      card.append(detail);
    }
  }
  card.append(node("h4", "Source excerpts"));
  for (const source of data.sources) {
    const detail = node("details", undefined, "source");
    detail.append(node("summary", `[${source.citation}] ${source.filename} · ${source.location}`));
    detail.append(node("p", source.text));
    card.append(detail);
  }
  return card;
}

get("ingest-form").addEventListener("submit", event => {
  event.preventDefault();
  indexFiles("/api/ingest", new FormData(event.currentTarget));
});
get("sample").addEventListener("click", () => indexFiles("/api/ingest/corpus"));
get("query-form").addEventListener("submit", async event => {
  event.preventDefault();
  const button = get("ask");
  const output = get("results");
  const status = get("query-status");
  button.disabled = true;
  get("export").hidden = true;
  output.replaceChildren();
  status.textContent = "Retrieving passages and generating answers…";
  try {
    const mode = new FormData(event.currentTarget).get("mode");
    lastResponse = await api("/api/query", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({question: get("question").value, mode})
    });
    for (const [kind, data] of Object.entries(lastResponse.results).sort(([a], [b]) => Number(a === "graph") - Number(b === "graph"))) {
      output.append(renderResult(kind, data));
    }
    get("export").hidden = mode !== "compare";
    status.textContent = "";
  } catch (error) {
    status.textContent = error.message;
  } finally {
    button.disabled = false;
  }
});

get("export").addEventListener("click", () => {
  const report = ["# Vector-only vs. Graph RAG", "", lastResponse.question, "", `Model — ${lastResponse.model}`, ""];
  for (const kind of ["vector", "graph"]) {
    const result = lastResponse.results[kind];
    report.push(`## ${titles[kind]}`, "", result.answer || "Answer generation unavailable.", "",
      `Retrieval — ${result.retrieval_ms} ms. Generation — ${result.generation_ms} ms.`, "");
    if (result.notice) report.push(result.notice, "");
    for (const path of result.paths) {
      report.push(`Path — ${path.nodes.join(" · ")}`, "");
      for (const step of path.steps) {
        report.push(`- ${step.subject} —[${step.predicate}]→ ${step.object} [${step.citation}] — ${step.quote}`);
      }
      report.push("");
    }
    for (const source of result.sources) {
      report.push(`- [${source.citation}] ${source.filename}, ${source.location} — ${source.text}`);
    }
    report.push("");
  }
  const url = URL.createObjectURL(new Blob([report.join("\n")], {type: "text/markdown;charset=utf-8"}));
  const link = node("a");
  link.href = url;
  link.download = "rag-comparison.md";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

refreshCorpus().catch(error => { get("counts").textContent = error.message; });
