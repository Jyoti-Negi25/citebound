# Changelog

## 0.5.2

- The `metadata` field is published under its API name again. It is declared
  with a `validation_alias` now: FastAPI serialises response models with
  `by_alias=True`, so a plain `alias` read the ORM column correctly and then
  leaked the column name `doc_metadata` as the JSON key.
- The container runs as a non-root user, which meant it could not create the
  default SQLite file in the root-owned working directory and failed to start
  with no database configured. State now lives in a declared `/data` volume.
- Coverage is configured for greenlet concurrency. SQLAlchemy's async layer runs
  queries inside greenlets and the default tracer loses every frame that resumes
  in one, so route handlers that await a query were reported at 61% while the
  tests were plainly driving them.

## 0.5.1

- Query logging moved into its own transaction. A refused question raises, the
  request-scoped session rolls back, and the log row went with it, so the half
  of the traffic most worth analysing was never recorded.
- Chunks that span sibling sections are labelled with the longest common heading
  prefix rather than the heading of their first line. A chunk containing both
  "Refunds > Eligibility" and "Refunds > Processing time" is now cited as
  "Refunds"; before, half its text sat under a precise and wrong locator.
- A change of top-level heading always ends a chunk, however small it is.
- The extractive answerer requires a minimum term overlap before quoting a
  passage. Asking about refund timing used to return the refund sentence and an
  unrelated shipping sentence that happened to contain the word "days".
- Locators no longer repeat the document title when it is also the first
  heading, which is the normal shape of a Markdown file.

## 0.5.0

- Postgres queries rebuilt as SQLAlchemy Core constructs. The hand-written SQL
  worked but ignored schema translation, so the same statement that ran against
  the default schema failed against a translated one.
- Postgres integration suite: pgvector distance, `ts_rank_cd`, `SKIP LOCKED`
  dequeue with two workers, and an Alembic drift check. One test cross-checks
  that pgvector and the in-process numpy scan rank the same corpus identically.
- Documented, and pinned by tests, that the two lexical backends disagree about
  recall and not only about scale: `plainto_tsquery` is conjunctive and stems,
  the BM25 index is disjunctive and does not.

## 0.4.0

- Blob storage, so an asynchronous worker can read back the bytes it was queued
  to process. Database-backed by default, with a filesystem implementation.
- Ingestion failures are recorded rather than lost: the failure is written after
  a rollback and outside the transaction that failed, and `run_job` returns a
  sentinel instead of raising so the enclosing commit does not erase it.
- Retry budget on ingestion jobs; a document is only marked failed once the
  budget is spent.

## 0.3.0

- Hybrid retrieval with reciprocal rank fusion, replacing vector-only search.
- Citation validation on the LLM backends: markers are parsed and checked
  against the passages actually supplied, and an uncited answer is refused.
- `/search` exposes per-ranker positions, so "why did this come back?" is
  answerable without a debugger.

## 0.2.0

- PDF, DOCX and HTML extraction. Heading paths are read from DOCX styles and
  from Markdown and HTML structure, and deliberately not guessed for PDFs.
- Multi-tenancy on API keys, scoped in SQL rather than filtered afterwards.

## 0.1.0

- FastAPI service, Markdown and plain text ingestion, chunking with exact
  character spans, SQLite and Postgres storage, extractive answering.
