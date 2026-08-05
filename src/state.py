import psycopg
from typing import List, Optional
import datetime


class StateManager:
    """
    Manages the PostgreSQL database for tracking filesystem state.
    """

    def __init__(self, db_conn_info: str = "dbname=postgres user=postgres"):
        self.conn_info = db_conn_info
        self._init_db()

    def _get_connection(self):
        return psycopg.connect(self.conn_info, autocommit=True)

    def _init_db(self):
        """Initializes the database schema."""
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS file_state (
                        path TEXT PRIMARY KEY,
                        hash TEXT NOT NULL,
                        mtime BIGINT NOT NULL,
                        last_seen BIGINT NOT NULL
                    )
                """)
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS indexed_state (
                        hash TEXT PRIMARY KEY,
                        indexed_time TIMESTAMPTZ NOT NULL,
                        filebody_indexed BOOLEAN NOT NULL DEFAULT FALSE
                    )
                """)
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS path_tags (
                        path TEXT PRIMARY KEY,
                        tags TEXT[]
                    )
                """)
                # Lookup all paths sharing the same content hash.
                cur.execute("CREATE INDEX IF NOT EXISTS idx_hash ON file_state (hash)")
                # Find stale paths during full cleanup scans.
                cur.execute(
                    "CREATE INDEX IF NOT EXISTS idx_last_seen ON file_state (last_seen)"
                )
                # Check whether a stale hash is still referenced by any live path.
                cur.execute(
                    "CREATE INDEX IF NOT EXISTS idx_hash_last_seen ON file_state (hash, last_seen)"
                )
                # Find stale paths within scoped cleanup scans.
                cur.execute(
                    "CREATE INDEX IF NOT EXISTS idx_last_seen_path ON file_state (last_seen, path)"
                )

    def get_file_state(self, path: str) -> Optional[dict]:
        """Retrieves the hash and mtime for a given file path."""
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT hash, mtime FROM file_state WHERE path = %s",
                    (path,),
                )
                row = cur.fetchone()
                if row:
                    return {"hash": row[0], "mtime": row[1]}
                return None

    def get_paths_by_hash(self, hash: str) -> List[str]:
        """Retrieves all valid file paths associated with a given content hash."""
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT path FROM file_state WHERE hash = %s", (hash,))
                return [row[0] for row in cur.fetchall()]

    def get_path_tags(self, path: str) -> List[str]:
        """Retrieves path_tags for a given file path."""
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT tags FROM path_tags WHERE path = %s",
                    (path,),
                )
                row = cur.fetchone()
                if row:
                    return row[0] or []
                return []

    def get_path_tags_batched(self, paths: List[str]) -> dict:
        """Retrieves path_tags and indexed state for a given list of file paths."""
        if not paths:
            return {}
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT p.path, pt.tags, i.indexed_time, i.filebody_indexed
                    FROM UNNEST(%s::text[]) AS p(path)
                    LEFT JOIN path_tags pt ON p.path = pt.path
                    LEFT JOIN file_state fs ON p.path = fs.path
                    LEFT JOIN indexed_state i ON fs.hash = i.hash
                    WHERE pt.path IS NOT NULL OR fs.path IS NOT NULL
                    """,
                    (paths,),
                )
                return {
                    row[0]: {
                        "tags": row[1] or [],
                        "indexed_time": row[2],
                        "filebody_indexed": row[3] or False,
                    }
                    for row in cur.fetchall()
                }

    def update_path_tags(self, path: str, path_tags: List[str]) -> bool:
        """Updates path_tags for a given path. Returns True."""
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO path_tags (path, tags)
                    VALUES (%s, %s)
                    ON CONFLICT(path) DO UPDATE SET
                        tags = EXCLUDED.tags
                    """,
                    (path, path_tags),
                )
                # Invalidate file_state mtime so the next indexing pass picks up tag changes
                cur.execute(
                    "UPDATE file_state SET mtime = 0 WHERE path = %s",
                    (path,)
                )
                return True

    def update_last_seen(self, paths: List[str], scan_start_time: int):
        """Batch updates the last_seen timestamp for unchanged files."""
        if not paths:
            return
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                data = [(scan_start_time, path) for path in paths]
                cur.executemany(
                    "UPDATE file_state SET last_seen = %s WHERE path = %s", data
                )

    def record_indexed_time(self, indexed_records: List[tuple[str, bool]]):
        """Batch updates indexed_time and file body indexing state."""
        if not indexed_records:
            return

        indexed_time = datetime.datetime.now(datetime.timezone.utc)
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                data = [
                    (hash, indexed_time, filebody_indexed)
                    for hash, filebody_indexed in indexed_records
                ]
                cur.executemany(
                    """
                    INSERT INTO indexed_state (hash, indexed_time, filebody_indexed)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (hash) DO UPDATE SET
                        indexed_time = EXCLUDED.indexed_time,
                        filebody_indexed = EXCLUDED.filebody_indexed
                    """,
                    data
                )

    def upsert_file_state(
        self,
        path: str,
        hash: str,
        mtime: int,
        last_seen: int,
    ):
        """Inserts or updates the state of a new or modified file."""
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO file_state (path, hash, mtime, last_seen)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT(path) DO UPDATE SET
                        hash = EXCLUDED.hash,
                        mtime = EXCLUDED.mtime,
                        last_seen = EXCLUDED.last_seen
                """,
                    (path, hash, mtime, last_seen),
                )

    def iter_orphaned_indexed_hashes(
        self,
        scan_start_time: int,
        batch_size: int = 1000,
        path_prefix: Optional[str] = None,
    ):
        """
        Yields indexed hashes that no current path references.

        During scoped scans, paths outside the scanned prefix remain live even if their
        last_seen is older than this scan.
        """
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                query = """
                    SELECT i.hash FROM indexed_state i
                    WHERE NOT EXISTS (
                        SELECT 1 FROM file_state fs
                        WHERE fs.hash = i.hash
                        AND (
                            fs.last_seen >= %s
                            {path_clause}
                        )
                    )
                """
                params = [scan_start_time]
                path_clause = ""
                if path_prefix:
                    path_like = path_prefix + "/%"
                    path_clause = "OR fs.path NOT LIKE %s"
                    params.append(path_like)

                cur.execute(query.format(path_clause=path_clause), params)
                while True:
                    rows = cur.fetchmany(batch_size)
                    if not rows:
                        break
                    yield [row[0] for row in rows]

    def remove_ghost_paths(self, scan_start_time: int, path_prefix: Optional[str] = None):
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                if path_prefix:
                    path_like = path_prefix + "/%"
                    cur.execute(
                        "DELETE FROM file_state WHERE last_seen < %s AND path LIKE %s",
                        (scan_start_time, path_like),
                    )
                else:
                    cur.execute(
                        "DELETE FROM file_state WHERE last_seen < %s", (scan_start_time,)
                    )

    def get_stats(self) -> dict:
        """Returns the total number of files and how many are successfully indexed."""
        with self._get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) FROM file_state")
                scanned_files = cur.fetchone()[0]

                cur.execute('''
                    SELECT COUNT(*) FROM file_state f
                    JOIN indexed_state i ON f.hash = i.hash
                    WHERE i.filebody_indexed = TRUE
                ''')
                indexed_files = cur.fetchone()[0]

                return {
                    "scanned_files": scanned_files,
                    "indexed_files": indexed_files
                }
