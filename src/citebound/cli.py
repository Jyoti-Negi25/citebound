"""Command line interface.

    citebound serve
    citebound ingest handbook.pdf policies/*.md
    citebound search "refund window"
    citebound ask "how long do customers have to request a refund?"
    citebound worker

The ingest/search/ask subcommands talk to the database directly rather than to a
running server, which makes them usable for loading a corpus and for checking
retrieval without standing anything up.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from citebound.answering import build_answerer
from citebound.answering.base import format_locator
from citebound.config import get_settings
from citebound.db import create_all, make_engine, make_sessionmaker, session_scope
from citebound.embeddings import build_embedder
from citebound.errors import CiteboundError
from citebound.ingest import IngestionService
from citebound.retrieval.service import Retriever
from citebound.store.sql import SqlChunkStore


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="citebound", description=__doc__.splitlines()[0])
    parser.add_argument("--tenant", default="default", help="tenant id (default: default)")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="run the HTTP API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--reload", action="store_true")

    ingest = sub.add_parser("ingest", help="load files into the index")
    ingest.add_argument("paths", nargs="+", type=Path)

    search = sub.add_parser("search", help="retrieve passages without answering")
    search.add_argument("query")
    search.add_argument("--limit", type=int, default=5)
    search.add_argument("--json", action="store_true")

    ask = sub.add_parser("ask", help="answer a question with citations")
    ask.add_argument("question")
    ask.add_argument("--limit", type=int, default=8)
    ask.add_argument("--json", action="store_true")

    sub.add_parser("worker", help="run the ingestion worker")

    args = parser.parse_args(argv)
    try:
        if args.command == "serve":
            return _serve(args)
        return asyncio.run(_dispatch(args))
    except CiteboundError as exc:
        print(f"{exc.code}: {exc.message}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:  # pragma: no cover - interactive only
        return 130


def _serve(args: argparse.Namespace) -> int:  # pragma: no cover - starts a server
    import uvicorn

    uvicorn.run("citebound.api.app:app", host=args.host, port=args.port, reload=args.reload)
    return 0


async def _dispatch(args: argparse.Namespace) -> int:
    settings = get_settings()
    engine = make_engine(settings)
    try:
        await create_all(engine)
        sessions = make_sessionmaker(engine)
        store = SqlChunkStore(dialect=engine.dialect.name)
        embedder = build_embedder(settings)

        if args.command == "ingest":
            return await _ingest(sessions, store, embedder, settings, args)
        if args.command == "search":
            return await _search(sessions, store, embedder, args)
        if args.command == "ask":
            return await _ask(sessions, store, embedder, settings, args)
        return await _worker(sessions, store, embedder, settings)
    finally:
        await engine.dispose()


async def _ingest(sessions, store, embedder, settings, args) -> int:  # type: ignore[no-untyped-def]
    service = IngestionService(store, embedder, settings)
    failures = 0
    for path in args.paths:
        if not path.is_file():
            print(f"skipping {path}: not a file", file=sys.stderr)
            failures += 1
            continue
        data = path.read_bytes()
        try:
            async with session_scope(sessions) as session:
                document, created = await service.register(
                    session, tenant_id=args.tenant, data=data, filename=path.name
                )
                document_id = document.id
                if not created:
                    print(f"{path.name}: already indexed as {document_id}")
                    continue
            # Ingested inline rather than left for a worker: someone running
            # this at a shell wants the corpus ready when the command returns.
            async with session_scope(sessions) as session:
                count = await service.process(session, document_id=document_id, data=data)
            print(f"{path.name}: {count} chunks ({document_id})")
        except CiteboundError as exc:
            print(f"{path.name}: {exc.message}", file=sys.stderr)
            failures += 1
    return 1 if failures else 0


async def _search(sessions, store, embedder, args) -> int:  # type: ignore[no-untyped-def]
    retriever = Retriever(store, embedder)
    async with session_scope(sessions) as session:
        hits = await retriever.search(
            session, tenant_id=args.tenant, query=args.query, limit=args.limit
        )
    if args.json:
        print(
            json.dumps(
                [
                    {
                        "chunk_id": hit.passage.chunk_id,
                        "document": hit.passage.document_title,
                        "heading": hit.passage.heading_path,
                        "page": hit.passage.page,
                        "score": round(hit.score, 6),
                        "ranks": hit.ranks,
                        "text": hit.passage.text,
                    }
                    for hit in hits
                ],
                indent=2,
            )
        )
        return 0
    if not hits:
        print("no passages matched")
        return 0
    for index, hit in enumerate(hits, start=1):
        where = format_locator(
            hit.passage.document_title, hit.passage.heading_path, hit.passage.page
        )
        ranks = " ".join(f"{name}#{rank}" for name, rank in sorted(hit.ranks.items()))
        print(f"[{index}] {where}  score={hit.score:.4f}  {ranks}")
        print(f"    {_preview(hit.passage.text)}\n")
    return 0


async def _ask(sessions, store, embedder, settings, args) -> int:  # type: ignore[no-untyped-def]
    retriever = Retriever(store, embedder)
    answerer = build_answerer(settings)
    async with session_scope(sessions) as session:
        hits = await retriever.search(
            session, tenant_id=args.tenant, query=args.question, limit=args.limit
        )
    answer = answerer.answer(args.question, hits)

    if args.json:
        print(
            json.dumps(
                {
                    "answer": answer.text,
                    "backend": answer.backend,
                    "citations": [
                        {"marker": c.marker, "locator": c.locator, "quote": c.quote}
                        for c in answer.citations
                    ],
                },
                indent=2,
            )
        )
        return 0

    print(answer.text)
    print()
    for citation in answer.citations:
        print(f"[{citation.marker}] {citation.locator}")
    return 0


async def _worker(sessions, store, embedder, settings) -> int:  # type: ignore[no-untyped-def]
    from citebound.worker import IngestWorker

    worker = IngestWorker(sessions, IngestionService(store, embedder, settings), settings)
    print(f"worker {worker.name} polling every {settings.worker_poll_seconds}s")
    await worker.run_forever()
    return 0


def _preview(text: str, width: int = 160) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= width else flat[:width].rsplit(" ", 1)[0] + "..."


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
