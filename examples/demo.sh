#!/usr/bin/env bash
# End to end with no database, no keys and no model. Everything below runs
# against SQLite with the local embedder and extractive answering.
#
#   ./examples/demo.sh
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CITEBOUND_DATABASE_URL="sqlite+aiosqlite:///${TMPDIR:-/tmp}/citebound-demo.db"
rm -f "${TMPDIR:-/tmp}/citebound-demo.db"

echo "== ingesting =="
citebound ingest "$here"/*.md

echo
echo "== retrieval only =="
citebound search "how long until a refund reaches my card" --limit 3

echo "== a question the corpus answers =="
citebound ask "how many days do customers have to request a refund?"

echo
echo "== a question it answers from the other document =="
citebound ask "how quickly must a severity one incident be acknowledged?"

echo
echo "== a question the corpus does not answer =="
if citebound ask "what is the capital city of Mongolia?"; then
  echo "unexpected: that should have been refused" >&2
  exit 1
fi
echo "(refused, as it should be)"
