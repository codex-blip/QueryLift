"use strict";
// Runs one query on a fresh copy of a database, away from the page, so that the page can stop it.
importScripts("vendor/sql-wasm.js");
const ready = initSqlJs({ locateFile: (file) => `vendor/${file}` });
ready.catch(() => {});  // every query reports it, see "unavailable"
const files = {};
const SHOWN = 200, MOST = 100000;
let newest = 0;

onmessage = async ({ data: { id, db, sql } }) => {
  newest = id;
  let base;
  try {
    const SQL = await ready;
    files[db] ??= fetch(`db/${db}.sqlite`).then((r) => { if (!r.ok) throw new Error(); return r.arrayBuffer(); });
    const file = await files[db];
    if (id !== newest) return;  // while the file was loading, the page asked for something else
    base = new SQL.Database(new Uint8Array(file));
    postMessage({ id, started: true });
    base.run("PRAGMA query_only = ON");
    let statements = 0;  // this only compiles them
    for (const all = base.iterateStatements(sql); !all.next().done;) statements++;
    if (statements > 1) throw new Error("You can only execute one statement at a time.");
    const query = base.prepare(sql), rows = [];
    let n = 0;
    while (n < MOST && query.step()) { if (n++ < SHOWN) rows.push(query.get().map((v) => v instanceof Uint8Array ? `<${v.length} bytes>` : v)); }
    postMessage({ id, result: { status: "ok", columns: query.getColumnNames(), rows, n_rows: n, truncated: n === MOST } });
  } catch (error) {
    if (!base) delete files[db];
    postMessage({ id, result: base ? { status: "error", error: String(error.message || error) } : { status: "unavailable" } });
  } finally { base?.close(); }
};
