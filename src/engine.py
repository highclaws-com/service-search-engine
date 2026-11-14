import os
import requests
import psycopg
from pgvector.psycopg import register_vector
from typing import List, Dict, Any, Optional
from collections import defaultdict

from emb_provider import emb_provider_api

HF_TOKEN = os.environ.get("HF_TOKEN")
EMBED_DIM = os.environ.get("EMBED_DIM")
_, EMBED_MAX_TOKENS = emb_provider_api(dict(token=HF_TOKEN), "placeholder.")


class EngineManager:
    """
    Manages PostgreSQL for vector chunks and Tantivy via an HTTP daemon for FTS.
    """

    def __init__(
        self,
        db_conn_info: str = "dbname=postgres user=postgres",
        fts_url: str = "http://127.0.0.1:8080",
    ):
        self.conn_info = db_conn_info
        self.fts_url = fts_url.rstrip("/")
        self._init_db()

    def _get_connection(self):
        conn = psycopg.connect(self.conn_info, autocommit=True)
        try:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        except psycopg.errors.InsufficientPrivilege:
            pass
        register_vector(conn)
        return conn

    def _init_db(self):
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(f"""
                    CREATE TABLE IF NOT EXISTS document_vec_chunks (
                        chunk_id SERIAL PRIMARY KEY,
                        hash TEXT NOT NULL,
                        start_byte INTEGER NOT NULL,
                        end_byte INTEGER NOT NULL,
                        vector halfvec({EMBED_DIM}),
                        tags TEXT[]
                    )
                """)
                cur.execute(
                    "CREATE INDEX IF NOT EXISTS idx_vec_hash ON document_vec_chunks (hash)"
                )
                cur.execute(
                    "CREATE INDEX IF NOT EXISTS idx_vec_tags ON document_vec_chunks USING GIN (tags)"
                )
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS document_texts (
                        hash TEXT PRIMARY KEY,
                        text TEXT NOT NULL
                    )
                """)

    # Rebuild only after this fraction of rows was inserted/deleted since last build.
    VECTOR_INDEX_REBUILD_RATIO = 0.2
    # Don't build the vector index at all below this many chunks.
    VECTOR_INDEX_MIN_ROWS = 1_000

    def optimize_vector_index(self):
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                # Calculate optimal number of lists for ivfflat
                cur.execute("SELECT COUNT(*) FROM document_vec_chunks")
                row_count = cur.fetchone()[0]

                if row_count < self.VECTOR_INDEX_MIN_ROWS:
                    print(f"Skipping vector index build: only {row_count} chunks.")
                    return

                # Gets two numbers:
                # 1. How many rows have been added or deleted so far (in total).
                # 2. The same number as it was at the last build. It is saved on
                #    the index as a note by the COMMENT ON INDEX line at the end
                #    of this function; no index means no note.
                # If the difference is under 20% of the rows, skip the rebuild.
                cur.execute("""
                    SELECT n_tup_ins + n_tup_del,
                           obj_description(to_regclass('idx_vec_vector'), 'pg_class')
                    FROM pg_stat_user_tables
                    WHERE relid = 'document_vec_chunks'::regclass
                """)
                changes, prev_changes = cur.fetchone()
                if prev_changes and prev_changes.isdigit():
                    delta = changes - int(prev_changes)
                    # Negative means Postgres reset its totals; fall through and rebuild.
                    if 0 <= delta < self.VECTOR_INDEX_REBUILD_RATIO * row_count:
                        print(f"Skipping vector index rebuild: {delta} rows changed since last build.")
                        return

                # Formula ref: https://github.com/pgvector/pgvector#ivfflat
                if row_count < 1_000_000:
                    centroids = max(10, int(row_count / 1_000))
                else:
                    import math
                    centroids = int(math.sqrt(row_count))

                # Boost maintenance_work_mem for faster index creation
                cur.execute("SET maintenance_work_mem = '256MB'")
                cur.execute("DROP INDEX IF EXISTS idx_vec_vector")
                print(f"Building IVFFlat: {centroids} centroids and {row_count} rows...")
                cur.execute(
                    f"""
                    CREATE INDEX idx_vec_vector
                    ON document_vec_chunks USING ivfflat (vector halfvec_cosine_ops)
                    WITH (lists = {centroids})
                    """
                )
                # Write the current total of added + deleted rows onto the new index,
                # so the next run can see how much changed since this build.
                cur.execute(f"COMMENT ON INDEX idx_vec_vector IS '{int(changes)}'")

    @classmethod
    def split_chunks(cls, text: str, max_chars=1000, overlap=None):
        """
        Splits text into chunks of at most `max_chars`, with specified `overlap`.
        Returns a list of dictionaries containing chunk metadata (excluding vectors).
        """
        if overlap is None:
            overlap = int(0.1 * max_chars)
        chunks = []
        text_length = len(text)
        start = 0
        while start < text_length:
            end = min(start + max_chars, text_length)

            # Try to find a nice breaking point (newline or space) if not at the end
            if end < text_length:
                # Look back up to overlap characters for a newline
                last_newline = text.rfind("\n", max(start, end - overlap), end)
                if last_newline != -1:
                    end = last_newline + 1
                else:
                    # Look back for a space
                    last_space = text.rfind(" ", max(start, end - overlap), end)
                    if last_space != -1:
                        end = last_space + 1

            chunk_dict = {
                "start_byte": start,
                "end_byte": end,
                "text": text[start:end],
            }
            chunks.append(chunk_dict)

            if end == text_length:
                break

            start = max(0, end - overlap)

        return chunks

    @classmethod
    def embedding(cls, chunk_text):
        vector, _ = emb_provider_api(dict(token=HF_TOKEN), chunk_text)
        assert EMBED_DIM and len(vector) >= int(EMBED_DIM), (
            f"EMBED_DIM {EMBED_DIM} not satisfied by vector of length {len(vector)}!"
        )
        return vector[: int(EMBED_DIM)]

    def insert_semantic_docs(self, docs: List[Dict[str, Any]]):
        max_chars = EMBED_MAX_TOKENS * 4

        all_chunks = []
        for doc in docs:
            doc_chunks = self.split_chunks(doc["text"], max_chars=max_chars)
            print(
                f"  -> Vectorizing {doc['info']} ({len(doc_chunks)} chunks)...",
                flush=True,
            )
            for i, chunk in enumerate(doc_chunks):
                if i > 0 and i % 50 == 0:
                    print(
                        f"     ... processed {i}/{len(doc_chunks)} chunks", flush=True
                    )

                try:
                    all_chunks.append(
                        (
                            doc["hash"],
                            chunk["start_byte"],
                            chunk["end_byte"],
                            self.embedding(chunk["text"]),
                            doc.get("tags", []),
                        )
                    )
                except Exception as e:
                    print(
                        f"     Warning: Failed to embed chunk {i + 1}/{len(doc_chunks)}: {e}"
                    )

        if not all_chunks:
            return 0

        with self._get_connection() as conn:
            # The bounded parsed body is checked for NULs before batching, making
            # rejection unlikely; accept the risk of rolling back the entire buffer
            # to preserve batch indexing.
            with conn.transaction(), conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO document_vec_chunks (hash, start_byte, end_byte, vector, tags)
                    VALUES (%s, %s, %s, %s, %s)
                """,
                    all_chunks,
                )
                cur.executemany(
                    """
                    INSERT INTO document_texts (hash, text)
                    VALUES (%s, %s)
                    ON CONFLICT (hash) DO UPDATE SET text = EXCLUDED.text
                """,
                    [(doc["hash"], doc["text"]) for doc in docs]
                )
        return len(all_chunks)

    def insert_keywords_docs(self, docs: List[Dict[str, Any]], commit: bool = True):
        if not docs:
            return

        docs_payload = []
        max_chars = 100_000  # 100KB max chars
        for doc in docs:
            doc_chunks = self.split_chunks(doc["text"], max_chars=max_chars)
            for i, chunk in enumerate(doc_chunks):
                # Copy the list so we don't mutate the original tags
                tags = list(doc.get("tags", []))
                if i > 0:
                    tags.append(f"[fts_chunk:{i+1}]")

                docs_payload.append(
                    {
                        "hash": doc["hash"],
                        "text": chunk["text"],
                        "tags": tags,
                        "mtime": doc.get("mtime", 0),
                        "start_byte": chunk["start_byte"],
                        "end_byte": chunk["end_byte"],
                    }
                )

        try:
            requests.post(
                f"{self.fts_url}/index_docs",
                json={"docs": docs_payload, "commit": commit},
                timeout=16,
            )
        except requests.RequestException as e:
            print(f"Warning: Failed to index FTS documents: {e}")

    def delete_by_hashes(self, hashes: List[str], batch_size: int = 128):
        if not hashes:
            return 0

        # 1. Prune Postgres
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                for i in range(0, len(hashes), batch_size):
                    batch = hashes[i : i + batch_size]
                    cur.execute(
                        "DELETE FROM document_vec_chunks WHERE hash = ANY(%s)",
                        (batch,),
                    )
                    cur.execute(
                        "DELETE FROM document_texts WHERE hash = ANY(%s)",
                        (batch,),
                    )

        # 2. Prune Tantivy FTS via Daemon
        try:
            resp = requests.post(
                f"{self.fts_url}/delete",
                json={"hashes": hashes},
                timeout=30,
            )
            resp.raise_for_status()
        except requests.RequestException as e:
            print(f"Warning: Failed to delete from FTS daemon: {e}")
            return 0

        # 3. Drop indexed markers only after Tantivy deletion succeeds so failed
        # FTS cleanups can be retried by the next index run.
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                for i in range(0, len(hashes), batch_size):
                    batch = hashes[i : i + batch_size]
                    cur.execute(
                        "DELETE FROM indexed_state WHERE hash = ANY(%s)",
                        (batch,),
                    )
        return len(hashes)

    def _enrich_with_state(self, results: List[Dict[str, Any]], path_prefix: Optional[str] = None):
        if not results:
            return results

        hashes = list(set(res["hash"] for res in results))
        if not hashes:
            return results

        hash_to_paths = defaultdict(list)
        hash_to_mtime = {}

        with self._get_connection() as conn:
            with conn.cursor() as cur:
                if path_prefix:
                    path_like = path_prefix if path_prefix.endswith('/') else path_prefix + '/'
                    path_like = f"{path_like}%"
                    order_by_clause = "ORDER BY CASE WHEN path LIKE %s::text THEN 1 ELSE 0 END DESC, path ASC"
                    params = (hashes, path_like)
                else:
                    order_by_clause = "ORDER BY path ASC"
                    params = (hashes,)

                cur.execute(f"""
                    SELECT h.hash, fs.path, pt.tags, fs.mtime
                    FROM unnest(%s::text[]) AS h(hash)
                    CROSS JOIN LATERAL (
                        SELECT path, mtime
                        FROM file_state
                        WHERE hash = h.hash
                        {order_by_clause}
                        LIMIT 5
                    ) fs
                    LEFT JOIN path_tags pt ON fs.path = pt.path
                """, params)

                # Fetch all rows and then process them
                rows = cur.fetchall()

                # Because we don't have an outer ORDER BY, we sort the rows in Python
                # to guarantee the correct order for each hash's paths
                if path_prefix:
                    rows.sort(key=lambda x: (
                        x[0], # hash
                        0 if x[1].startswith(path_prefix) else 1, # path_prefix match first
                        x[1] # path asc
                    ))
                else:
                    rows.sort(key=lambda x: (x[0], x[1]))

                for row in rows:
                    hash, path, tags, mtime = row
                    if path:
                        hash_to_paths[hash].append({"path": path, "tags": tags or []})
                    if mtime:
                        hash_to_mtime[hash] = mtime

        for res in results:
            res["paths"] = hash_to_paths.get(res["hash"], [])
            res["mtime"] = hash_to_mtime.get(res["hash"], 0)

        return results

    def search_vector(
        self,
        query_vector: List[float],
        tags: Optional[List[str]] = None,
        mtime_gte: Optional[int] = None,
        mtime_lte: Optional[int] = None,
        path_prefix: Optional[str] = None,
        limit: int = 10,
        snippet_margin: int = 20,
        enrich: bool = True,
    ):
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                query = """
                    SELECT hash, start_byte, end_byte, vector <=> %s::halfvec AS distance
                    FROM document_vec_chunks
                """
                params: list[Any] = [query_vector]
                where_clauses = []

                if mtime_gte is not None or mtime_lte is not None:
                    time_conditions = []
                    if mtime_gte is not None:
                        time_conditions.append("mtime >= %s")
                        params.append(mtime_gte)
                    if mtime_lte is not None:
                        time_conditions.append("mtime <= %s")
                        params.append(mtime_lte)

                    time_clause = " AND ".join(time_conditions)
                    where_clauses.append(f"hash IN (SELECT hash FROM file_state WHERE {time_clause})")

                if tags:
                    where_clauses.append("tags @> %s")
                    params.append(tags)

                if where_clauses:
                    query += " WHERE " + " AND ".join(where_clauses)

                query += " ORDER BY distance ASC LIMIT %s"
                params.append(limit)

                cur.execute(query, params)
                rows = cur.fetchall()

                # Fetch full text for snippets
                doc_texts = {}
                if hashes_to_fetch := list(set([row[0] for row in rows])):
                    cur.execute(
                        "SELECT hash, text FROM document_texts WHERE hash = ANY(%s)",
                        (hashes_to_fetch,),
                    )
                    for h, t in cur.fetchall():
                        doc_texts[h] = t

                results = []
                for row in rows:
                    hash, start_byte, end_byte, dist = row
                    text = doc_texts.get(hash, "")
                    snippet = ""
                    if text:
                        header_offset = text.find("\n\n")
                        if header_offset != -1:
                            header_offset += 2
                        else:
                            header_offset = 0

                        ctx_start = max(
                            header_offset, header_offset + start_byte - snippet_margin
                        )
                        ctx_end = min(
                            len(text), header_offset + end_byte + snippet_margin
                        )
                        snippet = text[ctx_start:ctx_end]
                        if ctx_start > header_offset:
                            snippet = "..." + snippet
                        if ctx_end < len(text):
                            snippet = snippet + "..."

                    results.append(
                        {
                            "hash": hash,
                            "start_byte": start_byte,
                            "end_byte": end_byte,
                            "score": max(0.0, 1.0 - dist),
                            "snippet": snippet,
                        }
                    )
                if enrich:
                    return self._enrich_with_state(results, path_prefix=path_prefix)
                return results

    def search_fts(
        self,
        keyword_query: str,
        tags: Optional[List[str]] = None,
        mtime_gte: Optional[int] = None,
        mtime_lte: Optional[int] = None,
        path_prefix: Optional[str] = None,
        limit: int = 10,
        snippet_length: int = 200,
        enrich: bool = True,
    ):
        try:
            payload = dict(
                q=keyword_query,
                limit=limit,
                tags=(tags or []),
                snippet_length=snippet_length,
            )
            if mtime_gte is not None:
                payload["mtime_gte"] = mtime_gte
            if mtime_lte is not None:
                payload["mtime_lte"] = mtime_lte

            resp = requests.post(
                f"{self.fts_url}/search",
                json=payload,
                timeout=10,
            )
            if resp.status_code == 200:
                # Returning (hash, score, snippet)
                results = resp.json()
                if enrich:
                    return self._enrich_with_state(results, path_prefix=path_prefix)
                return results
            return []
        except requests.RequestException as e:
            print(f"Warning: Failed to query FTS daemon: {e}")
            return []

    def hybrid_search(
        self,
        query_vector: List[float],
        keyword_query: str,
        tags: Optional[List[str]] = None,
        mtime_gte: Optional[int] = None,
        mtime_lte: Optional[int] = None,
        path_prefix: Optional[str] = None,
        limit: int = 10,
        snippet_margin: int = 20,
        snippet_length: int = 200,
    ):
        # Over-fetch candidates (limit * 2) in hybrid search
        vec_results = []
        if query_vector:
            vec_results = self.search_vector(
                query_vector, tags=tags, mtime_gte=mtime_gte, mtime_lte=mtime_lte,
                limit=limit * 2, snippet_margin=snippet_margin, enrich=False
            )

        fts_results = self.search_fts(
            keyword_query, tags=tags, mtime_gte=mtime_gte, mtime_lte=mtime_lte,
            limit=limit * 2, snippet_length=snippet_length, enrich=False
        )

        # 1. Process FTS ranks (best chunk per hash)
        fts_dict = dict()
        for rank, res in enumerate(fts_results, 1):
            hash = res["hash"]
            if hash not in fts_dict:
                fts_dict[hash] = dict(**res, rank=rank)

        # 2. Process Vector ranks (best chunk per hash)
        vec_dict = dict()
        for rank, res in enumerate(vec_results, 1):
            hash = res["hash"]
            if hash not in vec_dict:
                vec_dict[hash] = dict(**res, rank=rank)

        # 3. Combine and sort
        rrf = lambda rank: 1.0 / (60 + rank) if rank is not None else 0.0
        final_results = []
        for hash in set(list(fts_dict.keys()) + list(vec_dict.keys())):
            fts_item = fts_dict.get(hash, dict())
            vec_item = vec_dict.get(hash, dict())
            final_results.append(
                dict(
                    hash=hash,
                    fts_score=fts_item.get("score", 0),
                    vec_score=vec_item.get("score", 0),
                    fts_snippet=fts_item.get("snippet", ""),
                    vec_snippet=vec_item.get("snippet", ""),
                    fts_start_byte=fts_item.get("start_byte", 0),
                    fts_end_byte=fts_item.get("end_byte", -1),
                    vec_start_byte=vec_item.get("start_byte", 0),
                    vec_end_byte=vec_item.get("end_byte", -1),
                    score=rrf(fts_item.get("rank")) + rrf(vec_item.get("rank")),
                )
            )

        final_results.sort(key=lambda x: x["score"], reverse=True)
        return self._enrich_with_state(final_results[:limit], path_prefix=path_prefix)
