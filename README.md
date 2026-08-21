# citebound

[![CI](https://github.com/Jyoti-Negi25/citebound/actions/workflows/ci.yml/badge.svg)](https://github.com/Jyoti-Negi25/citebound/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A document question-answering service. Ask it something your corpus does not
cover and it returns 422, not a confident paragraph with an empty citation list.

```
$ citebound ingest handbook.md
handbook.md: 2 chunks (fbde1f3d4d3a4edc8362ecacf75d6e9e)

$ citebound ask "how many days do customers have to request a refund?"
Customers may request a refund within 30 days of purchase. [1]

[1] Acme Support Handbook > Refunds

$ citebound ask "what is the airspeed velocity of an unladen swallow?"
no_evidence: no retrieved passage contains enough of the question's terms
```

Over HTTP:

```
$ curl -F file=@handbook.md localhost:8000/documents
$ curl -sX POST localhost:8000/ask -H 'content-type: application/json' \
    -d '{"question":"how long do card refunds take to settle?"}' | jq
{
  "question": "how long do card refunds take to settle?",
  "answer": "Card refunds settle in five to seven business days. [1]",
  "citations": [
    {
      "marker": 1,
      "chunk_id": "19e457118a194e6daf2fcd5ba04fd4ef",
      "document_id": "056ec59c62df448a81ecbcc8b8f5e453",
      "document_title": "Acme Support Handbook",
      "heading": "Acme Support Handbook > Refunds",
      "page": null,
      "char_start": 0,
      "char_end": 382,
      "quote": "Customers may request a refund within 30 days of purchase. Orders placed with a promotional discount of more than 40 percent are final sale and are not eligible for a refund.\n\nApproved refunds are returned to the original payment method. Card refunds settle in five to seven business days. Bank transfers can take up to...",
      "locator": "Acme Support Handbook > Refunds"
    }
  ],
  "backend": "extractive",
  "model": null,
  "usage": {},
  "took_ms": 42
}
```

The `quote` is the whole cited chunk, not just the sentence the answer used: the
citation points at a passage, and the offsets let a client highlight it. The
answer text itself is verbatim from that passage.

```
```

## The one guarantee

An answer cites the passages it came from, and an answer that cannot be
supported is refused. That sounds like a small thing and it is the whole design.
An unsupported answer is worse than no answer, because it is indistinguishable
from a supported one until somebody checks, and nobody checks.

So the citation is verified rather than trusted. The LLM backends are told to
emit `[1]`-style markers; what comes back is parsed and validated against the
passages that were actually supplied. Two cases get rejected:

- **No markers at all.** The model wrote a confident paragraph with no sources.
- **Markers outside the supplied range.** A model that cites `[7]` when six
  passages were given has not made an off-by-one worth guessing at. Clamping it
  to passage 6 would attach a real document to a claim nothing supports, so the
  citation is dropped, and if nothing is left the answer is refused.

`char_start` and `char_end` on each citation are offsets into the extracted
text, so a client can highlight the exact span rather than search for a
paraphrase. That only works because chunking guarantees
`chunk.text == document.text[chunk.char_start:chunk.char_end]` exactly. There is
a test that asserts it for every chunk of every fixture at three chunk sizes.

## Running it

```
pip install -e ".[dev]"
citebound ingest docs/*.md
citebound ask "..."
```

`examples/demo.sh` runs the whole thing end to end, including the refusal path.

That works with no database, no API key and no model: SQLite on disk, a
deterministic local embedder, and extractive answering that quotes passages
verbatim. All four are development defaults, and `/readyz` says so rather than
leaving it in a startup log nobody reads six months later:

```json
{
  "status": "ready",
  "warnings": [
    "no API keys configured: every request is unauthenticated",
    "SQLite backend: vector search is a full scan and there is no concurrency",
    "hashing embedder: lexical-strength retrieval only, no semantic matching",
    "extractive answering: passages are quoted, not synthesised"
  ]
}
```

The real stack is one command:

```
docker compose up --build     # Postgres + pgvector, migrations, API, worker
```

## Retrieval

Two rankers, fused by rank.

**Vector.** pgvector's cosine distance with an HNSW index on Postgres. Elsewhere
the vectors are loaded and the similarity is a numpy matrix multiply, which is a
full scan of the tenant's corpus per query. Fine for tests and a laptop, not a
production strategy, which is what `/readyz` is warning about.

**Lexical.** `ts_rank_cd` over a GIN index on Postgres. Elsewhere, an Okapi BM25
implementation in this repository rather than a dependency, because having it be
readable is what makes the difference between the two backends explainable.

They are combined with [reciprocal rank
fusion](https://dl.acm.org/doi/10.1145/1571941.1572114), which reads positions
and ignores scores. The obvious alternative, normalising both scales and adding
them, does not survive contact with these two rankers:

- A cosine similarity lives in `[-1, 1]` and clusters tightly near the top. A
  BM25 score is unbounded and depends on corpus statistics. `ts_rank_cd` is a
  third scale again. Min-max normalising any of them makes the result depend on
  how many candidates were retrieved, which is a knob nobody intends to tune.
- They do not even agree on what a *match* is. `plainto_tsquery` is conjunctive,
  so "refund window" matches nothing when no passage contains "window". BM25 is
  disjunctive and happily returns the refund passages. Postgres stems, so
  "refund" reaches "refunds"; the BM25 index does not.

Both of those differences are pinned by integration tests against a real
Postgres. Two rankers that disagree about recall *and* about scale cannot be
usefully combined by adding numbers, but their orderings still carry
information.

The candidate pool is deliberately wider than the returned result. A passage the
vector side ranks 30th and the lexical side ranks 2nd is exactly what hybrid
retrieval exists to surface, and a pool the size of the output would never see
it.

`GET /search` returns the passages without an answer, with `ranks` showing where
each ranker placed each one. When an answer looks wrong, the first question is
always whether retrieval found the right passage, and this turns a vague
complaint into a reproducible one.

## Chunking

Three rules, in priority order.

1. **A chunk is a contiguous span of the document.** Not a reassembled
   paraphrase. This is what makes a citation resolvable.
2. **Prefer to break where the document breaks.** A heading change is a real
   topic boundary. A change of *top-level* heading always breaks, however small
   the chunk: merging the end of "Refunds" into the start of "Shipping" produces
   a passage that cannot be honestly labelled as either.
3. **Overlap only within a heading.** Carrying the tail of the previous chunk
   forward helps when an answer straddles a boundary. Carrying it across a
   heading pulls unrelated text into a passage that may then be cited for a
   claim it does not support.

When a chunk does span sibling sections, its heading is the longest common
prefix of what it contains, not the heading of its first line. A chunk holding
"Refunds > Eligibility" and "Refunds > Processing time" is cited as "Refunds".
Labelling it with the first would attach a precise, wrong locator to half its
text, and a citation that is confidently wrong is worse than one that is vague.

Token counts are estimated rather than tokenised. Counting exactly would mean
depending on one model's tokeniser, and the number is a budget, not a bill. The
estimator runs slightly high on English prose so a chunk budgeted at 320 does
not arrive at 400.

## Formats

Markdown, plain text, HTML, PDF and DOCX. Dispatch is by filename suffix first
and content type second, because browsers send `application/octet-stream` for
anything they do not recognise and command line clients often send nothing
useful at all.

Structure is read where it exists and not invented where it does not. A `.docx`
names its heading levels in paragraph styles, so the heading path is read. A PDF
has no headings, only glyphs at positions, and inferring them from font size is
unreliable enough that a wrong locator is worse than an empty one, so PDFs get
page numbers instead. HTML uses the standard library parser; BeautifulSoup is
not worth the dependency for input that is usually an exported document.

## Multi-tenancy

An API key maps to a tenant (`CITEBOUND_API_KEYS=key:tenant,key:tenant`) and
every query is scoped to it in SQL rather than filtered afterwards. Loading by
primary key and comparing the tenant is the same code one refactor away from
forgetting the comparison, and the failure mode is cross-tenant disclosure.

Fetching another tenant's document by id returns 404, not 403. A 403 confirms
the id is real to someone guessing. Deduplication is scoped per tenant for the
same reason: a shared content-hash space would let one tenant learn whether
another already holds a file by watching for a dedupe hit.

The tenancy tests are the most important ones in the suite. Everything else
being wrong produces a bad answer; this being wrong shows one customer another
customer's documents.

## Ingestion

Uploads return 202, not 201. The document row exists when the request returns
but its chunks do not, and its `status` says so. Returning 201 would imply the
document is searchable, and a client that queried for it immediately would get
nothing and reasonably conclude the upload failed.

The work is queued in a database table rather than a broker, which is a decision
rather than an omission. Ingestion is already transactional with the document
row: a job that succeeds and a document that becomes `ready` have to happen
together or not at all. With the queue in the same database that is one commit.
With a broker it is a distributed commit, and the usual answer to a distributed
commit is an outbox table, which is this table with extra steps.

The costs are real. Postgres gets safe multi-worker dequeue from
`SELECT ... FOR UPDATE SKIP LOCKED`, which has a test proving two workers never
receive the same job; SQLite gets a single-writer approximation that is fine for
development and nothing else. Neither gives fan-out, delayed delivery, or a
replayable dead-letter queue. When ingestion outgrows one database, this is the
piece to replace, and the interface is four methods wide.

A failing document is retried three times before it is marked failed, so a
transient embedding-API error does not show a user a permanently broken upload.
Each job runs in its own transaction: one malformed PDF must not roll back the
good documents claimed alongside it.

## Configuration

Everything is `CITEBOUND_`-prefixed. See `.env.example`. The interesting ones:

| variable | default | note |
| --- | --- | --- |
| `CITEBOUND_DATABASE_URL` | SQLite file | `postgresql+asyncpg://...` for real use |
| `CITEBOUND_API_KEYS` | empty | `key:tenant` pairs; empty disables auth |
| `CITEBOUND_EMBEDDING_BACKEND` | `hashing` | or `openai` |
| `CITEBOUND_ANSWER_BACKEND` | `extractive` | or `openai`, `anthropic` |
| `CITEBOUND_CHUNK_TOKENS` | 320 | overlap must be smaller, and is validated |
| `CITEBOUND_MAX_CONTEXT_CHUNKS` | 8 | passages given to the answerer |

Changing `CITEBOUND_EMBEDDING_DIMENSIONS` requires a migration and a re-embed of
every document. Vectors of one width cannot be reinterpreted as another, and the
store raises a specific error rather than returning nonsense if it happens.

## Tests

273 tests. `pytest` runs them all offline against SQLite. The Postgres
integration tests are skipped unless you point them at a database:

```
docker run -d -p 55432:5432 -e POSTGRES_PASSWORD=citebound \
  -e POSTGRES_USER=citebound -e POSTGRES_DB=citebound pgvector/pgvector:pg16
CITEBOUND_TEST_DATABASE_URL=postgresql+asyncpg://citebound:citebound@localhost:55432/citebound \
  pytest tests/test_postgres.py
```

Those seventeen are worth the setup. The SQLite suite exercises the generic
paths and says nothing about the pgvector operator, `ts_rank_cd`, `SKIP LOCKED`,
or whether the Alembic migration still matches the models. That last one is
invisible otherwise: the test suite builds its schema from the metadata, so a
column added without a migration passes everything and fails on deploy.

One of them cross-checks that pgvector and the in-process numpy scan rank the
same corpus identically. Two implementations of the same idea that disagree is a
bug in one of them, and without that test it would be a bug nobody notices.

CI additionally builds the Docker image and asserts the container becomes
healthy, because a Dockerfile that no longer builds is not something a unit test
will ever tell you about.

## What this is not

- **Not an agent.** One question, one retrieval, one answer. No tool use, no
  follow-up queries, no query rewriting.
- **No reranker.** A cross-encoder over the fused shortlist is the single
  highest-value thing missing, and it needs a model this does not want to
  require.
- **No OCR.** A scanned PDF is rejected with a message saying so, rather than
  ingested as zero chunks and quietly returning nothing forever.
- **No incremental re-indexing.** Re-ingesting a document drops and rebuilds all
  of its chunks.
- **The hashing embedder is not semantic.** It matches on shared vocabulary. It
  will find "refund period" from "refund window" because both contain "refund",
  and it has no idea "reimbursement" is related to either. There is a test
  asserting exactly that, so nobody discovers it in production.
- **Blobs live in the database by default.** Fine to tens of megabytes; a
  `FilesystemBlobStore` is included, and an S3 or SeaweedFS one is the same four
  methods with a different client.

## Development

```
uv venv && uv pip install -e ".[dev]"
pytest
ruff check . && ruff format --check . && mypy
alembic upgrade head
```

## License

MIT
