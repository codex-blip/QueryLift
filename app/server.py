"""The web app: ask a question in English, watch the system find the tables, write SQL, check it and answer.

python app/server.py            # then open http://127.0.0.1:8000
python app/server.py --fake     # the page without a model, to work on the design

Only this computer can reach it. SQL runs read-only and with a time limit, whether the model or the user wrote it.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from querylift.assistant import Assistant, all_databases, as_table, load_assistant
from querylift.correct import TIMEOUT_S
from querylift.data import ROOT, SPLITS, db_path, load_split
from querylift.executor import execute

STATIC = Path(__file__).parent / "static"
ADAPTER = "r16_all/step_11936"
MAX_QUESTION = 500
MAX_ROWS = 10_000  # of a query that the user wrote; the page shows 200
# Only this computer can connect. With its usual event loop on Windows, the server stops listening for good as soon as a
# connection is broken off while it is being accepted.
SERVER = {"host": "127.0.0.1", "loop": "asyncio:SelectorEventLoop"}


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION)
    database: str | None = None
    careful: bool = True


class Query(BaseModel):
    sql: str = Field(max_length=5000)
    database: str


def create_app(assistant: Assistant, splits: tuple[str, ...]) -> FastAPI:
    app = FastAPI(title="QueryLift", docs_url=None, redoc_url=None, openapi_url=None)
    # Another website could give its own name the address 127.0.0.1 and then read from here. Its name is refused.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.exception_handler(RequestValidationError)
    def refuse(_request, _error):  # the usual message repeats the input, and crashes if that is broken text
        return JSONResponse({"detail": "this request is not valid"}, 422)

    suggestions: dict[str, list[str]] = {}
    for e in (e for split in splits for e in load_split(split)):
        if not e.gold_empty:
            suggestions.setdefault(e.db_id, []).append(e.question)
    for db, questions in suggestions.items():
        distinct = sorted(set(questions))
        suggestions[db] = random.Random(db).sample(distinct, min(4, len(distinct)))

    @app.get("/")
    def page():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/databases")
    def databases():
        return [{"name": db, "tables": len(assistant.schemas[db]), "questions": suggestions[db]} for db in sorted(suggestions)]

    @app.post("/api/ask")
    def ask(q: Question):
        if q.database is not None and q.database not in assistant.schemas:
            raise HTTPException(404, "unknown database")
        if not q.question.strip():
            raise HTTPException(422, "empty question")

        def events():
            try:
                for event in assistant.ask(q.question, q.database, q.careful):
                    yield json.dumps(event) + "\n"
            except Exception as error:  # the page shows it instead of waiting forever
                yield json.dumps({"type": "failed", "error": f"{type(error).__name__}: {error}"[:300]}) + "\n"

        return StreamingResponse(events(), media_type="application/x-ndjson")

    @app.post("/api/run")
    def run(q: Query):
        if q.database not in assistant.schemas:
            raise HTTPException(404, "unknown database")
        return as_table(execute(db_path(q.database), q.sql, TIMEOUT_S, MAX_ROWS))

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


class FakeGenerator:
    """Answers with a fixed query, to work on the page while the GPU is busy."""
    answer_start, temperature, seed = "SELECT", 0.0, 0

    def generate(self, prompts):
        import time
        from types import SimpleNamespace
        time.sleep(0.4)
        prompt = prompts[0] if isinstance(prompts[0], str) else prompts[0][0]["content"]
        table = prompt[prompt.rindex("CREATE TABLE ") + 13:].split(" (")[0]
        text = " * FROM nothing" if self.seed == 2 else f" count(*) FROM {table}" if self.seed == 3 else f" * FROM {table} LIMIT 20"
        return [SimpleNamespace(text=text)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--adapter", default=ADAPTER)
    parser.add_argument("--fake", action="store_true")
    args = parser.parse_args()
    import uvicorn

    if not args.fake and not (ROOT / "adapters" / args.adapter / "adapter_model.safetensors").is_file():
        raise SystemExit(f"adapters/{args.adapter} is missing. Unpack querylift-weights.zip from the release page into {ROOT}, see README.md. "
                         "To look at the page without a model: --fake")
    # Offered in the list: databases that the model was not trained on. The search looks at all of them.
    splits = ("val", "dev") if (SPLITS / "dev.jsonl").exists() else ("val",)
    print("loading, this takes about a minute …", flush=True)
    if args.fake:
        assistant = Assistant(FakeGenerator(), None, all_databases())
    else:
        try:
            assistant = load_assistant(args.adapter)
        except OSError as error:
            raise SystemExit(f"A model could not be loaded. If it was never downloaded: scripts/download_model.py\n{error}") from None
    print(f"ready: http://127.0.0.1:{args.port}", flush=True)
    uvicorn.run(create_app(assistant, splits), port=args.port, log_level="warning", **SERVER,
                timeout_graceful_shutdown=3)  # Ctrl+C does not wait for an answer that is being written


if __name__ == "__main__":
    main()
