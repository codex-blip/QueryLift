"use strict";
const $ = (id) => document.getElementById(id);
const el = (tag, text, cls) => {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;  // never innerHTML: questions, SQL and data are untrusted text
  if (cls) node.className = cls;
  return node;
};
const plural = (n, word) => `${n.toLocaleString("en")} ${word}${n === 1 ? "" : "s"}`;
let databases = [], current = null, given = true, attempts = [], modelSql = "", verdict = null;
let newest = 0;  // number of the last question or query. The page shows one result, so what arrives for an older one is ignored
// Colour of a vote: from which share of equal answers on, and how many of such answers were right on the final test.
// The limits were chosen on the validation questions, see analysis/step7/agreement.py.
const LEVELS = [["high", 1, 89, "all agreed"], ["medium", 0.8, 68, "at least 80% agreed, but not all"], ["low", 0, 51, "fewer than 80% agreed"]];

// ---------- SQL colours ----------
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
function layout(sql) {  // one clause per line; text in quotes stays as it is
  return sql.split(/('(?:[^']|'')*'|"(?:[^"]|"")*")/).map((part, i) => i % 2 ? part :
    part.replace(/\s+/g, " ").replace(/ (FROM|WHERE|GROUP BY|ORDER BY|HAVING|LIMIT|UNION|INTERSECT|EXCEPT|(?:LEFT |INNER |CROSS )?JOIN)\b/gi, "\n$1")).join("");
}
function setSql(sql) { $("sql").value = sql; colour(sql, $("colours")); }

// ---------- result table ----------
function showResult(result) {
  const box = $("table"), say = (text, cls) => { box.append(el("p", text, cls)); $("spoken").textContent = text; };
  box.replaceChildren();
  $("count").textContent = $("spoken").textContent = "";
  if (result.status !== "ok") {
    const why = result.status === "timeout" ? "The query took longer than 5 seconds." : result.error || "There is no query to run.";
    return say(`This query does not run. ${why}`, "message bad");
  }
  if (!result.rows.length) return say("The query runs, but finds nothing.", "message");
  const table = el("table"), head = el("tr"), body = el("tbody");
  result.columns.forEach((name, i) => head.append(el("th", name, typeof result.rows[0][i] === "number" ? "num" : "")));
  result.rows.forEach((row) => {
    const line = el("tr");
    row.forEach((v) => line.append(v === null ? el("td", "NULL", "null") : el("td", String(v), typeof v === "number" ? "num" : "")));
    body.append(line);
  });
  table.append(el("thead"), body);
  table.tHead.append(head);
  box.append(table);
  box.scrollTop = 0;
  $("count").textContent = $("spoken").textContent = plural(result.n_rows, "row") + (result.truncated ? " or more" : "") +
    (result.rows.length < result.n_rows ? `, the first ${result.rows.length} are shown` : "");
}

// ---------- events from the server ----------
const show = {
  context(e) {
    [current, given] = [e.database, e.given];
    $("context").hidden = false;
    $("found").textContent = e.given ? e.database : `Chose ${e.database}. Next best: ${e.found.filter((d) => d !== e.database).slice(0, 3).join(", ")}`;
    $("tables").replaceChildren(...e.tables.map((t) => {
      const card = el("div", undefined, "db-table");
      card.dataset.name = t.name.toLowerCase();
      card.append(el("h4", t.name), el("p", t.columns.map((c) => c.name).join(", ")));
      return card;
    }));
    $("schema").textContent = e.schema;
    $("status").textContent = `Writing SQL for ${e.database} …`;
  },
  examples(e) {
    $("examples").hidden = !e.examples.length;
    $("example-list").replaceChildren(...e.examples.map((x) => {
      const item = el("li", x.question);
      item.append(el("code", x.sql));
      return item;
    }));
  },
  attempt(e) {
    attempts.push(e);
    $("attempts").hidden = false;
    const bad = e.status !== "ok", item = el("li");
    item.append(el("span", e.label), el("code", e.sql || "no SQL"),
      el("span", bad ? (e.status === "timeout" ? "too slow" : "does not run") : e.empty ? "finds nothing" : plural(e.n_rows, "row"), bad ? "out bad" : "out"));
    if (bad && e.error) item.append(el("span", e.error, "extra"));
    if (e.repaired_from) item.append(el("span", "A wrong table alias was corrected by rule.", "extra"));
    $("attempt-list").append(item);
    $("progress").textContent = plural(attempts.length, "answer") + " so far";
  },
  answer(e) {
    $("answer").hidden = false;
    modelSql = e.sql ? layout(e.sql) : "";
    setSql(modelSql);
    showResult(e.result);
    [...$("attempt-list").children].forEach((item, i) => item.classList.toggle("agrees", e.careful ? e.agree.includes(i) : i === e.winner && e.asked > 1));
    const share = e.agree.length / e.asked, [level, , right, when] = LEVELS.find(([, from]) => share >= from);
    verdict = ["", "", ""];
    if (e.careful) {
      verdict = [e.agree.length ? `${e.agree.length} of ${e.asked} answers agree` : "No answer runs", level,
        e.agree.length ? `In the final test${given ? "" : ", where the database was always given"}, ${right}% of the answers were right when ${when}.` : ""];
      $("progress").textContent = e.asked < e.voters ? `Stopped after ${e.asked} of ${e.voters}, because the result was decided` : `All ${e.voters} answers were needed`;
    } else {
      $("progress").textContent = e.asked === 1 ? "The first answer found something" : `Asked ${e.asked} times, because earlier queries failed or found nothing`;
    }
    label(verdict);
    for (const card of $("tables").children) {
      if (!e.used_tables.includes(card.dataset.name)) continue;
      card.classList.add("used");
      card.firstChild.append(el("span", "used", "tag"));
    }
    $("status").textContent = `Done in ${e.seconds.toFixed(1)} seconds.`;
  },
  failed(e) { fail(e.error); },
};
function label([text, level, trust]) { $("confidence").textContent = text; $("confidence").className = level; $("trust").textContent = trust; }
function fail(text) { $("status").textContent = `Something went wrong: ${text}`; $("status").className = "bad"; }

$("ask").addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = $("question").value.trim();
  if (!question || $("go").disabled) return;
  $("go").disabled = true;
  newest++;
  $("status").className = "";
  $("status").textContent = "Looking for the right tables …";
  attempts = [];
  $("output").hidden = false;
  for (const id of ["answer", "attempts", "context", "examples"]) $(id).hidden = true;
  $("attempt-list").replaceChildren();
  try {
    const response = await fetch("/api/ask", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({
      question, database: $("database").value || null, careful: document.querySelector("[name=mode]:checked").value === "careful" }) });
    if (!response.ok) throw new Error(`the server answered with ${response.status}`);
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let rest = "", last = "";
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      const lines = (rest + value).split("\n");
      rest = lines.pop();
      for (const line of lines) { const e = JSON.parse(line); last = e.type; show[e.type](e); }
    }
    if (last !== "answer" && last !== "failed") throw new Error("the connection ended early");
  } catch (error) { fail(error.message); }
  $("go").disabled = false;
});

$("run").addEventListener("click", async () => {
  const mine = ++newest, sql = $("sql").value;
  $("table").replaceChildren(el("p", "Running …", "message"));  // the old result does not belong to this query
  $("count").textContent = $("spoken").textContent = "";
  label(["", "", ""]);
  try {
    const response = await fetch("/api/run", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ sql, database: current }) });
    if (!response.ok) throw new Error(`the server answered with ${response.status}`);
    const result = await response.json();
    if (mine !== newest) return;
    showResult(result);
    label(sql.trim() === modelSql.trim() ? verdict : ["Your own query", "", ""]);  // the vote was about the query of the model
    if ($("status").className === "bad") $("status").className = $("status").textContent = "";
  } catch (error) {
    if (mine !== newest) return;
    $("table").replaceChildren(el("p", "No result.", "message bad"));
    fail(error.message);
  }
});
$("copy").addEventListener("click", async () => {
  try { await navigator.clipboard.writeText($("sql").value); $("copy").textContent = "Copied"; } catch { $("copy").textContent = "Not allowed"; }
  setTimeout(() => { $("copy").textContent = "Copy"; }, 1500);
});
$("sql").addEventListener("input", () => colour($("sql").value, $("colours")));
$("question").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("ask").requestSubmit(); } });

function suggest() {
  const chosen = databases.find((d) => d.name === $("database").value);
  const pick = chosen ? chosen.questions.map((q) => [chosen.name, q])
    : ["ship_1", "swimming", "musical", "flight_1"].flatMap((n) => (databases.find((d) => d.name === n)?.questions || []).slice(0, 1).map((q) => [n, q]));
  $("suggestions").replaceChildren(...pick.map(([db, q]) => {
    const button = el("button", q);
    button.type = "button";
    button.addEventListener("click", () => { $("question").value = q; $("ask").requestSubmit(); });
    return button;
  }));
}
$("database").addEventListener("change", suggest);
fetch("/api/databases").then((r) => r.json()).then((list) => {
  databases = list;
  list.forEach((d) => { const o = el("option", `${d.name} (${plural(d.tables, "table")})`); o.value = d.name; $("database").append(o); });
  const asked = new URLSearchParams(location.search);  // /?q=…&db=…&mode=vote asks right away, for a link to a question
  if (databases.some((d) => d.name === asked.get("db"))) $("database").value = asked.get("db");
  if (asked.get("mode") === "vote") document.querySelector("[value=careful]").checked = true;
  suggest();
  if (asked.get("q")) { $("question").value = asked.get("q"); $("ask").requestSubmit(); }
}).catch(() => fail("the list of databases could not be loaded"));
