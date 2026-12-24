"use strict";
const $ = (id) => document.getElementById(id);
const el = (tag, text, cls) => {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;  // never innerHTML: questions, SQL and data are untrusted text
  if (cls) node.className = cls;
  return node;
};
const plural = (n, word) => `${n.toLocaleString("en")} ${word}${n === 1 ? "" : "s"}`;
const TIMEOUT = 5000;
const NAMES = {
  one: "One answer", tables5: "RAG: only the 5 best tables", similar3: "RAG: 3 similar solved questions", retry: "Repair, then retry with a hint",
  first_9: "Ask again until something is found", votefound_9: "Vote over 9 answers",
};
let site, shown = null, matches = [], savedResults = null;

// On <user>.github.io/<repository>/ the page can find its own repository
const pages = location.hostname.match(/^([\w-]+)\.github\.io$/);
if (pages) { $("repo").href = `https://github.com/${pages[1]}/${location.pathname.split("/")[1] || location.hostname}`; $("repo").hidden = false; }

// ---------- SQL ----------
const KEYWORDS = new Set(("select from where join inner left right outer cross natural on as group by order having limit offset distinct union all " +
  "intersect except and or not in like between is null case when then else end exists asc desc count sum avg min max cast with").split(" "));
function colour(sql, target) {
  target.replaceChildren();
  for (const [part] of sql.matchAll(/'(?:[^']|'')*'?|"(?:[^"]|"")*"?|\d+(?:\.\d+)?|\w+|\s+|[^\w\s]/g)) {
    const cls = /^['"]/.test(part) ? "s" : /^\d/.test(part) ? "n" : KEYWORDS.has(part.toLowerCase()) ? "k" : null;
    target.append(cls ? el("span", part, cls) : part);
  }
  target.append("\n");
}
const layout = (sql) => sql.split(/('(?:[^']|'')*'|"(?:[^"]|"")*")/).map((part, i) => i % 2 ? part :
  part.replace(/\s+/g, " ").replace(/ (FROM|WHERE|GROUP BY|ORDER BY|HAVING|LIMIT|UNION|INTERSECT|EXCEPT|(?:LEFT |INNER |CROSS )?JOIN)\b/gi, "\n$1")).join("");
function setSql(sql) { $("sql").value = sql; colour(sql, $("colours")); }

let worker, waiting = {}, number = 0;
function startWorker() {
  worker = new Worker("worker.js");
  worker.onmessage = ({ data }) => {
    const job = waiting[data.id];
    if (!job) return;
    if (data.started) {  // the clock starts when the database is loaded
      job.clock = setTimeout(() => {
        worker.terminate();
        const open = Object.values(waiting);
        waiting = {};
        startWorker();
        open.forEach((j) => j.done({ status: "timeout", columns: [], rows: [], n_rows: 0 }));
      }, TIMEOUT);
      return;
    }
    clearTimeout(job.clock);
    delete waiting[data.id];
    job.done(data.result);
  };
  worker.onerror = () => {
    const open = Object.values(waiting);
    waiting = {};
    open.forEach((j) => j.done({ status: "error", error: "SQLite could not be loaded in this browser", columns: [], rows: [], n_rows: 0 }));
  };
}
async function runSql(db, sql) {
  if (site.databases[db].saved) {
    savedResults ??= fetch("data/results_large.json").then((r) => r.json());
    return (await savedResults)[sql] || { status: "error", error: "no result was saved for this query", columns: [], rows: [], n_rows: 0 };
  }
  if (!worker) startWorker();
  return new Promise((done) => { const id = ++number; waiting[id] = { done }; worker.postMessage({ id, db, sql }); });
}

function showResult(result) {
  const box = $("table");
  box.replaceChildren();
  $("count").textContent = "";
  if (result.status !== "ok") {
    box.append(el("p", `This query does not run. ${result.status === "timeout" ? "It took longer than 5 seconds." : result.error || ""}`, "message bad"));
    return;
  }
  if (!result.rows.length) { box.append(el("p", "The query runs, but finds nothing.", "message")); return; }
  const table = el("table"), head = el("tr"), body = el("tbody");
  result.columns.forEach((name, i) => head.append(el("th", name, typeof result.rows[0][i] === "number" ? "num" : "")));
  result.rows.forEach((row) => {
    const line = el("tr");
    row.forEach((v) => line.append(v === null ? el("td", "NULL", "null") : el("td", String(v), typeof v === "number" ? "num" : "")));
    body.append(line);
  });
  const top = el("thead");
  top.append(head);
  table.append(top, body);
  box.append(table);
  box.scrollTop = 0;
  $("count").textContent = plural(result.n_rows, "row") + (result.truncated ? " or more" : "") + (result.rows.length < result.n_rows ? `, the first ${result.rows.length} are shown` : "");
}
let latest = 0;
async function show(sql, title) {
  const mine = ++latest;
  $("result-heading").textContent = title;
  $("table").replaceChildren(el("p", "Running …", "message"));
  $("count").textContent = "";
  let result;
  try { result = await runSql(shown.db, sql); } catch { result = { status: "error", error: "The data could not be loaded.", rows: [] }; }
  if (mine === latest) showResult(result);
}

// ---------- results ----------
function drawChart() {
  const low = 60, high = 80, x = (v) => `${100 * (v - low) / (high - low)}%`;
  const interval = ([v, a, b]) => `${v.toFixed(1)}% [${a.toFixed(1)}, ${b.toFixed(1)}]`;
  const tip = $("tip");
  for (const r of site.results) {
    const row = el("div", undefined, r.method === "first_9" ? "bar-row chosen" : "bar-row"), track = el("div", undefined, "track");
    const [a, b] = [r.original[0], r.tuned[0]];
    const link = el("i", undefined, "link"); link.style.left = x(a); link.style.width = `${100 * (b - a) / (high - low)}%`;
    const place = (node, v) => { node.style.left = x(v); return node; };
    track.append(link, place(el("span", a.toFixed(1), "value left"), a), place(el("span", b.toFixed(1), "value right"), b),
      place(el("i", undefined, "dot original"), a), place(el("i", undefined, "dot tuned"), b));
    row.append(el("span", NAMES[r.method], "name"), track);
    const text = `${NAMES[r.method]}, with 95% intervals\nOriginal: ${interval(r.original)}\nFine-tuned: ${interval(r.tuned)}`;
    row.tabIndex = 0;
    row.setAttribute("aria-label", text.replaceAll("\n", ". "));
    row.setAttribute("role", "img");
    const at = (left, top) => { tip.textContent = text; tip.hidden = false; tip.style.left = `${Math.max(4, Math.min(left, innerWidth - tip.offsetWidth - 8))}px`; tip.style.top = `${Math.max(4, top - tip.offsetHeight - 12)}px`; };
    row.addEventListener("pointermove", (e) => at(e.clientX + 12, e.clientY));
    row.addEventListener("focus", () => { const b = track.getBoundingClientRect(); at(b.left, b.top + 8); });
    for (const gone of ["pointerleave", "blur"]) row.addEventListener(gone, () => { tip.hidden = true; });
    $("chart").append(row);
  }
  const axis = el("div", undefined, "bar-row axis"), ticks = el("div", undefined, "track");
  for (let v = low; v <= high; v += 5) { const t = el("span", `${v}%`); t.style.left = x(v); ticks.append(t); }
  axis.append(el("span", "", "name"), ticks);
  axis.setAttribute("aria-hidden", "true");
  $("chart").append(axis);
  const head = el("tr");
  head.append(el("th", "Method"), el("th", "Original model"), el("th", "Fine-tuned model"));
  $("numbers").append(head, ...site.results.map((r) => { const line = el("tr"); line.append(el("td", NAMES[r.method]), el("td", interval(r.original)), el("td", interval(r.tuned))); return line; }));
}

// ---------- questions ----------
const KINDS = {
  "": () => true, right: (q) => q.right, wrong: (q) => !q.right, fixed: (q) => q.right && !q.original.right, broken: (q) => !q.right && q.original.right,
};
function filter() {
  const words = $("search").value.toLowerCase().split(/\s+/).filter(Boolean), db = $("database").value, kind = KINDS[$("kind").value];
  matches = site.questions.filter((q) => (!db || q.db === db) && kind(q) && words.every((w) => q.q.toLowerCase().includes(w) || q.db.toLowerCase().includes(w)));
  $("matches").textContent = plural(matches.length, "question") + (matches.length > 200 ? ", the first 200 are listed" : "");
  $("list").replaceChildren(...matches.slice(0, 200).map((q) => {
    const item = el("li"), button = el("button");
    button.type = "button";
    button.dataset.id = q.id;
    button.append(el("span", q.q), el("span", `${q.right ? "✓ right" : "✗ wrong"}`, q.right ? "tag" : "tag bad"));
    button.setAttribute("aria-current", String(q === shown));
    button.addEventListener("click", () => { open(q); $("question").focus({ preventScroll: true }); $("detail").scrollIntoView({ block: "start" }); });
    item.append(button);
    return item;
  }));
  $("list").hidden = !matches.length;
  $("random").disabled = !matches.length;
}
const badge = (node, right, text) => { node.className = right ? "verdict" : "verdict bad"; node.textContent = text; return node; };
const outcome = (a) => a.status !== "ok" ? (a.status === "timeout" ? "too slow" : "does not run") : a.empty ? "finds nothing" : plural(a.rows, "row");

function open(q) {
  shown = q;
  history.replaceState(null, "", `#${q.id}`);
  $("detail").hidden = false;
  for (const b of $("list").querySelectorAll("button")) b.setAttribute("aria-current", String(b.dataset.id === q.id));
  $("question").textContent = q.q;
  $("where").textContent = `${q.db}, ${{ extra: "very hard" }[q.level] || q.level}`;
  $("verdict").replaceChildren(badge(el("span"), q.right, q.right ? "✓ Same result as the reference" : "✗ Not the result of the reference"));
  $("why").hidden = !q.why;
  $("why").textContent = q.why ? `${q.why}. ${q.note}` : "";
  const saved = site.databases[q.db].saved, answer = q.attempts[q.winner].sql;
  setSql(answer ? layout(answer) : "");
  $("sql").readOnly = saved;
  $("run").hidden = saved;
  $("reset").hidden = true;
  $("edit-note").textContent = saved ? "This database has 100 MB, too much for a web page. Its results were saved." : "You can edit the query and run it again.";
  show(answer || "", "Result");
  colour(q.original.sql ? layout(q.original.sql) : "no SQL", $("original"));
  colour(layout(q.gold), $("gold"));
  badge($("original-verdict"), q.original.right, q.original.right ? "✓ right" : "✗ wrong");
  $("original-note").textContent = q.original.error || outcome(q.original);
  const n = q.attempts.length;
  $("progress").textContent = (n === 1 ? "The first answer found something" : `Asked ${n} times, because earlier queries failed or found nothing`) + `. In a vote of 9, the winning result had ${plural(q.agree, "vote")}`;
  $("attempt-list").replaceChildren(...q.attempts.map((a, i) => {
    const bad = a.status !== "ok", item = el("li", undefined, i === q.winner && n > 1 ? "agrees" : "");
    item.append(el("span", site.voters[i]), el("code", a.sql || "no SQL"), el("span", outcome(a), bad ? "out bad" : "out"));
    if (bad && a.error) item.append(el("span", a.error, "extra"));
    if (a.repaired) item.append(el("span", "A wrong table alias was corrected by rule.", "extra"));
    return item;
  }));
  $("tables").replaceChildren(...q.tables.map((name) => {
    const used = q.used.includes(name.toLowerCase()), card = el("div", undefined, used ? "db-table used" : "db-table"), title = el("h4", name);
    if (used) title.append(el("span", "used", "tag"));
    card.append(title, el("p", site.databases[q.db].tables[name].join(", ")));
    return card;
  }));
}

$("sql").addEventListener("input", () => { colour($("sql").value, $("colours")); $("reset").hidden = false; });
$("run").addEventListener("click", () => {
  const own = $("sql").value.trim(), model = shown.attempts[shown.winner].sql;
  show(own, own === (model ? layout(model) : "") ? "Result" : "Result of your query");
});
$("reset").addEventListener("click", () => open(shown));
$("run-original").addEventListener("click", () => { show(shown.original.sql || "", "Result of the original model's query"); $("result-heading").scrollIntoView({ block: "center" }); });
$("run-gold").addEventListener("click", () => { show(shown.gold, "Result of the reference query"); $("result-heading").scrollIntoView({ block: "center" }); });
for (const id of ["search", "database", "kind"]) $(id).addEventListener("input", filter);
$("random").addEventListener("click", () => { open(matches[Math.floor(Math.random() * matches.length)]); $("detail").scrollIntoView({ block: "start" }); });
const fromLink = () => site.questions.find((q) => `#${q.id}` === location.hash);
addEventListener("hashchange", () => { const q = fromLink(); if (q) open(q); });

fetch("data/questions.json").then((r) => { if (!r.ok) throw new Error(); return r.json(); }).then((data) => {
  site = data;
  drawChart();
  for (const db of Object.keys(site.databases)) { const o = el("option", db); o.value = db; $("database").append(o); }
  filter();
  const linked = fromLink();
  open(linked || site.questions.find((q) => KINDS.fixed(q)));
  if (linked) $("detail").scrollIntoView({ block: "start" });
  else history.replaceState(null, "", location.pathname + location.search);
}).catch(() => { $("matches").textContent = "The answers could not be loaded. Please reload the page."; });
