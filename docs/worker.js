"use strict";
// Runs one query on a fresh copy of a database, away from the page, so that the page can stop it.
importScripts("vendor/sql-wasm.js");
const ready = initSqlJs({ locateFile: (file) => `vendor/${file}` });
const files = {};
const SHOWN = 200, MOST = 100000;

onmessage = async ({ data: { id, db, sql } }) => {
  let base;
  try {
    const SQL = await ready;
    files[db] ??= fetch(`db/${db}.sqlite`).then((r) => { if (!r.ok) throw new Error("the database could not be loaded"); return r.arrayBuffer(); });
    base = new SQL.Database(new Uint8Array(await files[db]));
    postMessage({ id, started: true });
    base.run("PRAGMA query_only = ON");
    const query = base.prepare(sql), rows = [];
    let n = 0;
    while (n < MOST && query.step()) { if (n++ < SHOWN) rows.push(query.get().map((v) => v instanceof Uint8Array ? `<${v.length} bytes>` : v)); }
    postMessage({ id, result: { status: "ok", columns: query.getColumnNames(), rows, n_rows: n, truncated: n === MOST } });
  } catch (error) {
    if (!base) delete files[db];
    postMessage({ id, result: { status: "error", error: String(error.message || error), columns: [], rows: [], n_rows: 0 } });
  } finally { base?.close(); }
};
