"use strict";

// Shows saved answers from examples.json. Nothing on this page calls an AI model.
const BOOKS = {
  "ml_playbook.html": "The Machine Learning Playbook",
  "playbook_python.html": "The Analyst’s Playbook, Python edition",
  "playbook_excel.html": "The Analyst’s Playbook, Excel edition",
  "workflow.html": "The Data Analytics Workflow",
  "DeeNexus-AI-for-Everyday-Work-Guide.pdf": "AI for Everyday Work",
};

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

// Text only: answers are never inserted as HTML.
function inline(parent, text, onCite) {
  const clean = text.replace(/\$([a-z] *= *\d+|\d+|[a-z])\$/gi, "$1");
  for (const part of clean.split(/(\*\*.+?\*\*|`[^`]+`|\[\d+(?:\s*,\s*\d+)*\][.,:;?)]*)/)) {
    if (!part) continue;
    if (/^\*\*.+\*\*$/.test(part)) inline(parent.appendChild(el("strong")), part.slice(2, -2), onCite);
    else if (/^`.+`$/.test(part)) parent.append(el("code", "", part.slice(1, -1)));
    else if (/^\[\d/.test(part)) {
      // Keep the numbers and the punctuation after them on one line.
      const group = parent.appendChild(el("span", "cites"));
      for (const n of part.match(/\d+/g)) {
        const button = el("button", "cite", n);
        button.type = "button";
        button.setAttribute("aria-label", `Show source ${n}`);
        button.addEventListener("click", () => onCite(Number(n), button));
        group.append(button);
      }
      group.append(part.slice(part.indexOf("]") + 1));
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

function bookNames(books) {
  const both = books.includes("playbook_python.html") && books.includes("playbook_excel.html");
  if (both && books.length === 2) return "The Analyst’s Playbook, Python and Excel editions";
  return books.map((b) => BOOKS[b] || b).join("; ");
}

function marking(item) {
  if (item.refused) return "Correctly turned away. It only answers from the books, so it doesn’t guess.";
  const found = item.found ? "Found the right part of the book." : "Missed the part of the book I expected.";
  const backed = item.backed === 1 ? "The book backs up everything it said."
    : `The book backs up ${Math.round(item.backed * 100)}% of what it said.`;
  return `${found} ${backed}`;
}

function answer(item) {
  const block = el("div", "answer");
  const rows = new Map();
  const onCite = (n, button) => {
    block.querySelectorAll(".on").forEach((x) => x.classList.remove("on"));
    button.classList.add("on");
    const row = rows.get(n);
    if (!row) return;
    row.classList.add("on");
    row.scrollIntoView({ block: "nearest" });
  };
  const main = block.appendChild(el("div"));
  if (item.meaning) main.append(el("p", "meaning", `In standard English: ${item.meaning}`));
  if (item.note) main.append(el("p", "note", item.note));
  main.append(prose(item.answer, onCite));

  const aside = block.appendChild(el("div", "sources"));
  if (item.citations.length) {
    aside.append(el("h4", "", "Where this came from"));
    const list = aside.appendChild(el("ul"));
    for (const c of item.citations) {
      const row = list.appendChild(el("li"));
      const heading = c.heading.split(" > ").pop();
      const book = bookNames(c.books);
      const words = el("span", "", heading === book ? "Opening section" : heading);
      words.append(el("span", "book", book));
      row.append(el("b", "", c.numbers.join(", ")), words);
      c.numbers.forEach((n) => rows.set(n, row));
    }
  }
  aside.append(el("h4", "", "How the test marked it"), el("p", "", marking(item)));
  return block;
}

async function load() {
  const root = document.getElementById("examples");
  try {
    const response = await fetch("examples.json");
    if (!response.ok) throw new Error(String(response.status));
    const groups = await response.json();
    for (const group of groups) {
      const section = root.appendChild(el("section", "group"));
      section.append(el("h2", "", group.title));
      for (const item of group.items) {
        const details = section.appendChild(el("details"));
        details.append(el("summary", "", item.question), answer(item));
      }
    }
    root.querySelector("details").open = true;
  } catch {
    root.replaceChildren(el("p", "", "The saved answers didn’t load. Reload the page to try again."));
  }
}

load();
