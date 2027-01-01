# Hybrid library retrieval in the isolated VM

The existing library chat works without TEI. Set `LIBRARY_TEI_SOCKET` and
`LIBRARY_EMBEDDING_MODEL` together to enable indexing. PostgreSQL uses
pgvector, SQLite keeps the exact NumPy implementation for development.
`LIBRARY_RERANK_SOCKET` independently enables the private BGE cross-encoder.

## Data boundary

Enable only after approving the encoder as a processor for **all** library owners.
The first pass sends the current transcript text of every saved meeting in
overlapping windows to the private encoder. Questions also go to that encoder.
No audio, saved analyses or historical versions are indexed. Keep request-body
logging off. Protect the vectors and database exports as sensitive data.

PostgreSQL stores one vector(1024), a Russian tsvector and source coordinates
per nonblank window, not a second raw transcript. Allow 4096 bytes for each
vector plus HNSW, GIN, lexemes and database overhead. Treat lexemes as
private text. BGE sees the question and at most 32 authorized titles and
excerpts; in this deployment both encoders run outside the isolated guest.
The worker processes one meeting at a time, in batches of eight windows, then
waits 60 seconds between scans. One meeting has a 180-second encoder budget;
rejected or malformed embeddings are retried on a later pass. Unchanged rows are skipped; a concurrent edit
invalidates the old matrix immediately and prevents a stale write. The model
ID, optional SHA and window layout are part of the cache key. If the server
reports no SHA, change its model path when changing weights.

Both SQL queries enforce ownership, filters and current revision. PostgreSQL
can use HNSW cosine distance (positive similarities) and GIN Russian text search.
The lexical channel takes up to 64 hits, at most three per meeting, plus live
tags. HNSW can refill up to three pages of 64 when long recordings dominate.
RRF sums 1/(60+rank) per matching window. Pending meetings form a separate
keyword ranking; their scores are not comparable to PostgreSQL ts_rank.
Positive vector scores can corroborate matching keywords. For vector-only
hits, discard scores below 0.01 and keep at most three below 0.30. These
are heuristics for the configured encoder, not universal confidence levels.
Optional BGE reranks up to 32 candidates in batches of eight with a shared
10-second deadline. A malformed response or any failed batch preserves
the entire RRF order. Repeated text is deprioritized. The answer uses up to
three excerpts per meeting and 16 total, not a complete analysis of all
summaries. Unavailable TEI leaves keyword search functional. Broad questions
and empty result sets can fall back to a scan. The planner may prefer an
exact scan on small or selective scopes.

## Activation after release approval

1. Verify the current VM release, backup and idle jobs. Build the reviewed
   image through Jenkins. Do not start the retired Arch web stack. On a
   staging clone first, provision pgvector >= 0.8 with matching PostgreSQL
   major version. Have the database administrator run `CREATE EXTENSION IF
   NOT EXISTS vector` in the application DB **before** Alembic upgrade to
   `018_library_chunks`. Verify `SELECT to_regclass('library_chunks')` is
   non-null and both `library_cosine` and `library_russian` exist. Without
   the extension the migration deliberately skips this optional projection.
   If already at 018 without the table, install vector, then during approved
   maintenance downgrade to 017 and upgrade to 018 again. Do not downgrade
   through unrelated later migrations. Before upgrading the guest, check
   the index size and the time to restore a fresh backup on the staging
   clone. A stock PostgreSQL image without the extension files cannot run
   the vector path or restore an indexed dump.
2. Use a separate supervised SSH reverse socket from the host running TEI
   to `isolated-services-01`, following the private GPU link pattern.
   The forwarding argument on the host is
   `-R /srv/vm-data/ds-live-io/tei.sock:127.0.0.1:8031`.
   For BGE use `-R /srv/vm-data/ds-live-io/bge.sock:127.0.0.1:8032`.
   The latter uses Arch's private `bge-p100` forward to Debian.
   Use a dedicated private directory or bind the existing transport directory
   where already authorized. Ensure only the web service UID can use the
   socket. On reconnect recreate the socket with the same permissions;
   mount its directory, not an individual socket inode. Do not change the
   firewall or expose TEI over a new TCP listener.
3. Configure the guest web service with the following settings (adjust
   the container-side mount path as needed). Use a single web worker for
   the initial backfill. Do not run multiple indexers against the same DB.

```yaml
environment:
  LIBRARY_TEI_SOCKET: /run/ds-io/tei.sock
  LIBRARY_EMBEDDING_MODEL: /data/models/giga-480m-fp16
  LIBRARY_RERANK_SOCKET: /run/ds-io/bge.sock
```

4. Before passing production text, verify `GET /info` through this socket
   as the application UID, compare `model_id` exactly and confirm that
   `POST /embed` returns normalized vectors for synthetic text. Verify
   the model's logging policy. For BGE check `/health` and `POST /rerank`
   with synthetic `query` and `texts`. Activate the web service and check `/health`.
5. Monitor progress without reading private text. Check the `encoder` string
   against the actual model and SHA (`None` when absent).

```sql
SELECT count(*) AS meetings,
       count(e.id) AS current_vectors
FROM saved_transcriptions AS t
LEFT JOIN library_embeddings AS e
  ON t.id = e.id AND t.revision = e.revision
 AND e.encoder = 'pg2:v1:1100:940:/data/models/giga-480m-fp16:None';
```

6. Check a paraphrase query with a known test meeting, source links, a
   restrictive filter and a transcript edit. Watch for `Library index refresh
   failed`, `Skipping a transcript`, `Library search using keywords only`
   or `keeping RRF` in web logs. Compare coverage with the expected total
   after a complete pass. Do not enable a second worker to clear a backlog.

## Rollback

Remove all three variables and recreate only the guest web service using its
approved deployment procedure. Disable the dedicated forwards. The additive
tables can remain unused. Downgrading 018 drops the index and is not
required for keyword search.

## Integration test

This is a release gate in addition to the default SQLite CI suite. Use an
empty disposable PostgreSQL database with `vector` installed. Never use a
live URL. Set `TEST_LIBRARY_POSTGRES_URL` to its asyncpg URL, then run:

```sh
DATABASE_URL="$TEST_LIBRARY_POSTGRES_URL" python -m alembic upgrade head
python -m pytest tests/test_library_postgres.py tests/test_library_chat.py
```

Check that the PostgreSQL tests actually run rather than skip. They exercise
the real SQL projections with deterministic encoder outputs, including edits,
pending rows, overlapping chunks, long meetings and a one-connection pool.
