"use strict";

// The live service. Empty until it is switched on; localhost is used when testing on this computer.
const LIVE_API = "";
const API = ["localhost", "127.0.0.1"].includes(location.hostname) ? "http://localhost:7860" : LIVE_API;
const WAKE_FOR_MS = 120000;

const BOOKS = {
  "ml_playbook.html": "The Machine Learning Playbook",
  "playbook_python.html": "The Analyst’s Playbook, Python edition",
  "playbook_excel.html": "The Analyst’s Playbook, Excel edition",
  "workflow.html": "The Data Analytics Workflow",
  "DeeNexus-AI-for-Everyday-Work-Guide.pdf": "AI for Everyday Work",
};

const $ = (id) => document.getElementById(id);
const session = crypto.randomUUID();
let ready = false;
let busy = false;

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

// Text only: answers are never inserted as HTML.
function inline(parent, text, onCite) {
  const clean = text.replace(/\$([a-z] *= *\d+|\d+|[a-z])\$/gi, "$1");
  for (const part of clean.split(/(\*\*.+?\*\*|`[^`]+`|\[\d+(?:\s*,\s*\d+)*\])/)) {
    if (!part) continue;
    if (/^\*\*.+\*\*$/.test(part)) inline(parent.appendChild(el("strong")), part.slice(2, -2), onCite);
    else if (/^`.+`$/.test(part)) parent.append(el("code", "", part.slice(1, -1)));
    else if (/^\[\d/.test(part)) {
      for (const n of part.match(/\d+/g)) {
        const button = el("button", "cite", n);
        button.type = "button";
        button.setAttribute("aria-label", `Show source ${n}`);
        button.addEventListener("click", () => onCite(Number(n), button));
        parent.append(button);
      }
    } else parent.append(part);
  }
}

function prose(text, onCite) {
  const body = el("div", "body");
  let list = null;
  for (const raw of text.split("\n")) {
    const line = raw.trim();
    if (!line) continue;
    const item = line.match(/^(?:([*-])|(\d+)[.)])\s+(.*)$/);
    if (item) {
      const tag = item[2] ? "ol" : "ul";
      if (!list || list.tagName.toLowerCase() !== tag) {
        list = body.appendChild(el(tag));
        if (item[2]) list.start = Number(item[2]);
      }
      inline(list.appendChild(el("li")), item[3], onCite);
    } else {
      list = null;
      inline(body.appendChild(el("p")), line.replace(/^#+\s*/, ""), onCite);
    }
  }
  return body;
}

function answerBlock(question, origin, result) {
  const block = el("article", "answer");
  block.append(el("h3", "", question), el("p", "origin", origin));
  const rows = new Map();
  const onCite = (n, button) => {
    block.querySelectorAll(".on").forEach((x) => x.classList.remove("on"));
    button.classList.add("on");
    const row = rows.get(n);
    if (!row) return;
    row.classList.add("on");
    row.scrollIntoView({ block: "nearest" });
  };
  block.append(prose(result.answer || "No answer came back. Please ask again.", onCite));

  const aside = el("aside", "sources");
  if (result.citations.length) {
    aside.append(el("h4", "", "Where this came from"));
    const list = aside.appendChild(el("ol"));
    for (const c of result.citations) {
      const row = list.appendChild(el("li"));
      const words = el("span", "", c.heading.split(" > ").pop());
      words.append(el("span", "book", BOOKS[c.source] || c.source));
      row.append(el("b", "", String(c.n)), words);
      rows.set(c.n, row);
    }
  } else if (result.refused) {
    aside.append(el("h4", "", "No source"), el("p", "", "It only answers from the books, so it won’t guess."));
  }
  block.append(aside);
  return block;
}

// The service lists cited passages in number order but without their numbers.
function numbered(result) {
  const used = [...new Set((result.answer.match(/\[\d+(?:\s*,\s*\d+)*\]/g) || [])
    .flatMap((m) => m.match(/\d+/g).map(Number)))].sort((a, b) => a - b);
  // A quiz lists every passage it was given, so there the list position is the number.
  const same = used.length === result.citations.length;
  return { ...result, citations: result.citations.map((c, i) => ({ ...c, n: same ? used[i] : i + 1 })) };
}

function setStatus(text) { $("status").textContent = text; }
function refresh() { $("send").disabled = !ready || busy; }
const pause = (ms) => new Promise((done) => setTimeout(done, ms));

async function wake() {
  if (!API) {
    setStatus("The live assistant isn’t switched on yet. You can read the saved answers below.");
    return;
  }
  const slow = setTimeout(() => setStatus(
    "Waking the live assistant. This can take about a minute, so try a saved answer while you wait."), 1500);
  const stopAt = Date.now() + WAKE_FOR_MS;
  while (!ready && Date.now() < stopAt) {
    try {
      const r = await fetch(`${API}/health`, { signal: AbortSignal.timeout(stopAt - Date.now()) });
      ready = r.ok;
    } catch { /* still waking */ }
    if (!ready) await pause(3000);
  }
  clearTimeout(slow);
  setStatus(ready ? "The live assistant is ready. You can ask follow-up questions too."
    : "The live assistant didn’t wake up. Reload the page to try again, or read a saved answer below.");
  refresh();
}

async function ask(question) {
  busy = true;
  refresh();
  setStatus("Looking in the books…");
  let block;
  try {
    const r = await fetch(`${API}/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: session, question }),
      signal: AbortSignal.timeout(90000),
    });
    const data = await r.json();
    if (!r.ok) throw new Error(typeof data.detail === "string" ? data.detail : "");
    block = answerBlock(question, "Live answer", numbered(data));
    $("question").value = "";
    setStatus("Answered below. You can ask a follow-up question.");
  } catch (err) {
    // Only show wording that our own service wrote; browser errors mean little to a visitor.
    const known = err.constructor === Error && err.message;
    const why = known || "The assistant couldn’t be reached. Your question is still in the box, so you can try again.";
    block = answerBlock(question, "No answer this time", { answer: why, citations: [] });
    block.classList.add("error");
    setStatus("That question didn’t get an answer. See below for why.");
  }
  show(block);
  busy = false;
  refresh();
}

function show(block) {
  document.querySelectorAll(".answer.example").forEach((x) => x.remove());
  document.querySelectorAll("#examples button").forEach((b) => b.setAttribute("aria-pressed", "false"));
  $("answers").prepend(block);
  block.scrollIntoView({
    block: "start",
    behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth",
  });
}

async function loadExamples() {
  try {
    const examples = await (await fetch("examples.json")).json();
    for (const example of examples) {
      const button = el("button");
      button.type = "button";
      button.setAttribute("aria-pressed", "false");
      button.append(el("span", "", example.question), el("span", "kind", example.label));
      button.addEventListener("click", () => {
        const block = answerBlock(example.question, `Saved answer. ${example.label}.`, example);
        block.classList.add("example");
        show(block);
        button.setAttribute("aria-pressed", "true");
      });
      $("examples").appendChild(el("li")).append(button);
    }
  } catch {
    $("examples").append(el("li", "", "The saved answers didn’t load. Reload the page to try again."));
  }
}

$("form").addEventListener("submit", (event) => {
  event.preventDefault();
  const question = $("question").value.trim();
  if (question && ready && !busy) ask(question);
});
$("question").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $("form").requestSubmit();
  }
});

loadExamples();
wake();
