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
  one: "One answer", tables5: "RAG: only the 5 best tables", similar3: "RAG: 3 similar solved questions", rule: "Repair by a rule",
  retry: "Repair, then up to 3 more tries after an error", first_9: "Repair, ask again until something is found", votefound_9: "Repair, vote over 9 answers",
};
let site, start, shown = null, matches = [], savedResults = null;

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

// The page shows one result, so only the newest query counts. A worker that is busy with an older one is replaced.
let worker = null, job = null, number = 0;
function stopWorker() { worker?.terminate(); worker = null; }
function finish(result) { clearTimeout(job.clock); const { done } = job; job = null; done(result); }
function send() { worker ??= startWorker(); worker.postMessage({ id: job.id, db: job.db, sql: job.sql }); }
function startWorker() {
  const made = new Worker("worker.js");
  made.onmessage = ({ data }) => {
    if (made !== worker || !job) return;
    if (data.id !== job.id) { if (data.started) { stopWorker(); send(); } return; }
    if (data.started) {  // the clock starts when the database is loaded
      job.clock = setTimeout(() => { stopWorker(); finish({ status: "timeout" }); }, TIMEOUT);
      return;
    }
    if (data.result.status === "unavailable") stopWorker();  // the next query loads everything again
    finish(data.result);
  };
  made.onerror = () => { stopWorker(); if (job) finish({ status: "unavailable" }); };
  return made;
}
async function runSql(db, sql) {
  const { saved } = site.databases[db];
  if (job?.clock || (job && saved)) stopWorker();  // with saved results nobody would notice that an old query starts late
  if (job) finish({ status: "replaced" });
  if (saved) {
    savedResults ??= fetch("data/results_large.json").then((r) => { if (!r.ok) throw new Error(); return r.json(); });
    try { return (await savedResults)[sql] || { status: "error", error: "No result was saved for it." }; } catch { savedResults = null; return { status: "unavailable" }; }
  }
  return new Promise((done) => { job = { id: ++number, db, sql, done }; send(); });
}

function showResult(result) {
  const box = $("table"), say = (text, cls) => { box.append(el("p", text, cls)); $("spoken").textContent = text; };
  box.replaceChildren();
  $("count").textContent = "";
  if (result.status === "unavailable") return say(`The data could not be loaded. Check your connection, then ${$("run").hidden ? "choose the question again" : "press Run"}.`, "message bad");
  if (result.status !== "ok") return say(`This query does not run. ${result.status === "timeout" ? "It took longer than 5 seconds." : result.error || ""}`, "message bad");
  if (!result.rows.length) return say("The query runs, but finds nothing.", "message");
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
  $("count").textContent = $("spoken").textContent = plural(result.n_rows, "row") + (result.truncated ? " or more" : "") +
    (result.rows.length < result.n_rows ? `, the first ${result.rows.length} are shown` : "");
}
let latest = 0;
async function show(sql, title) {
  const mine = ++latest;
  $("result-heading").textContent = title;
  $("table").replaceChildren(el("p", "Running …", "message"));
  $("count").textContent = $("spoken").textContent = "";
  const result = await runSql(shown.db, sql);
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
  "": () => true, right: (q) => q.right, wrong: (q) => !q.right, lucky: (q) => q.right && q.why !== undefined,  // only a lucky right answer has a reason
  fixed: (q) => q.right && !q.original.right, broken: (q) => !q.right && q.original.right,
};
const howMany = () => plural(matches.length, "question") + (matches.length > 200 ? ", the first 200 are listed" : "");
function filter() {
  const words = $("search").value.toLowerCase().split(/\s+/).filter(Boolean), db = $("database").value, kind = KINDS[$("kind").value];
  matches = site.questions.filter((q) => (!db || q.db === db) && kind(q) && words.every((w) => q.q.toLowerCase().includes(w) || q.db.toLowerCase().includes(w)));
  $("matches").textContent = howMany();
  $("list").replaceChildren(...matches.slice(0, 200).map((q) => {
    const item = el("li"), button = el("button");
    item.setAttribute("role", "presentation");
    button.type = "button";
    button.dataset.id = q.id;
    button.setAttribute("role", "option");
    button.append(el("span", q.q), el("span", `${q.right ? "✓ right" : "✗ wrong"}`, q.right ? "tag" : "tag bad"));
    button.addEventListener("click", () => choose(q));
    item.append(button);
    return item;
  }));
  markList();
  $("list").hidden = !matches.length;
  $("random").disabled = !matches.length;
}
function markList() {  // the whole list is one stop of the Tab key; the arrow keys move inside it
  const all = [...$("list").querySelectorAll("button")], current = all.find((b) => b.dataset.id === shown?.id);
  for (const b of all) { b.setAttribute("aria-selected", String(b === current)); b.tabIndex = b === (current || all[0]) ? 0 : -1; }
}
$("list").addEventListener("keydown", (e) => {
  const all = [...$("list").querySelectorAll("button")], i = all.indexOf(document.activeElement);
  const next = all[{ ArrowDown: i + 1, ArrowUp: i - 1, Home: 0, End: all.length - 1 }[e.key]];
  if (i < 0 || !next) return;
  e.preventDefault();
  all[i].tabIndex = -1;
  next.tabIndex = 0;
  next.focus();
});
const badge = (node, right, text) => { node.className = right ? "verdict" : "verdict bad"; node.textContent = text; return node; };
const outcome = (a) => a.status !== "ok" ? (a.status === "timeout" ? "too slow" : "does not run") : a.empty ? "finds nothing" : plural(a.rows, "row");

function choose(q) {
  if (location.hash !== `#${q.id}`) history.pushState(null, "", `#${q.id}`);  // so that Back returns to the question before
  open(q);
  $("question").focus({ preventScroll: true });
  $("detail").scrollIntoView({ block: "start" });
}
function open(q) {
  shown = q;
  $("detail").hidden = false;
  markList();
  $("question").textContent = q.q;
  $("where").textContent = `${q.db}, ${{ extra: "very hard" }[q.level] || q.level}`;
  $("verdict").replaceChildren(badge(el("span"), q.right, q.right ? "✓ The system's answer has the same result as the reference" : "✗ The system's answer does not have the result of the reference"));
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
  $("original-note").textContent = (q.original.error || outcome(q.original)) + (q.original.luck ? `. Right only by luck. ${q.original.luck}` : "");
  const n = q.attempts.length;
  $("progress").textContent = (n === 1 ? "The first answer found something" : `Asked ${n} times, because earlier queries failed or found nothing`) + ". " +
    (!q.agree ? "None of 9 answers runs." : q.voted ? `In a vote of 9 answers, this result gets ${plural(q.agree, "vote")}.` : `In a vote of 9 answers, another result wins with ${plural(q.agree, "vote")}.`);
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
$("reset").addEventListener("click", () => { open(shown); $("sql").focus(); });
$("run-original").addEventListener("click", () => { show(shown.original.sql || "", "Result of the original model's query"); $("result-heading").scrollIntoView({ block: "center" }); });
$("run-gold").addEventListener("click", () => { show(shown.gold, "Result of the reference query"); $("result-heading").scrollIntoView({ block: "center" }); });
for (const id of ["search", "database", "kind"]) $(id).addEventListener("input", filter);
$("random").addEventListener("click", () => choose(matches[Math.floor(Math.random() * matches.length)]));
function followAddress() {  // index.html#dev-00042 opens that question
  const id = location.hash.slice(1), linked = site.questions.find((q) => q.id === id);
  $("matches").textContent = (id && !linked ? `There is no question “${id}”. ` : "") + howMany();
  open(linked || start);
  return linked;
}
addEventListener("hashchange", () => { if (site) followAddress(); });

fetch("data/questions.json").then((r) => { if (!r.ok) throw new Error(); return r.json(); }).then((data) => {
  site = data;
  drawChart();
  for (const db of Object.keys(site.databases)) { const o = el("option", db); o.value = db; $("database").append(o); }
  start = site.questions.find((q) => KINDS.fixed(q));
  filter();
  if (followAddress()) $("detail").scrollIntoView({ block: "start" });
}).catch(() => { $("matches").textContent = "The answers could not be loaded. Please reload the page."; });
