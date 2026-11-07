import os
import time
import argparse
import hashlib
import re
import psycopg
from collections import deque

from ext_parser import parse_file, probe_file
from engine import EngineManager
from state import StateManager

fast_buffer = []
slow_buffer = []

# Directories holding VCS data, dependencies, virtualenvs, caches and build
# output: large, machine-generated and rarely useful as search results.
DEFAULT_STOP_DIRS = [
    "/.git/", "/.hg/", "/.svn/",
    "/node_modules/", "/bower_components/", "/vendor/",
    "/.venv/", "/venv/", "/site-packages/",
    "/__pycache__/", "/.mypy_cache/", "/.pytest_cache/", "/.ruff_cache/", "/.tox/",
    "/.next/", "/.nuxt/", "/.turbo/", "/.cache/",
    "/dist/", "/build/", "/target/",
]

# Lockfiles and other generated files skipped by exact basename.
STOP_FILENAMES = {
    "package-lock.json", "npm-shrinkwrap.json", "pnpm-lock.yaml", "yarn.lock",
    "bun.lockb", "composer.lock", "Gemfile.lock", "Podfile.lock",
    "pubspec.lock", "go.sum", ".DS_Store",
}

# Generated files skipped by suffix (matched against the lowercased basename).
STOP_SUFFIXES = (".lock", ".min.js", ".min.css", ".map")


def get_indexer_progress(limit: int = 10):
    index_buffer = []
    for fts_doc, vec_doc in slow_buffer[-limit:]:
        item = dict()
        item["info"] = fts_doc.get("info", dict())
        item["fts_doc_length"] = len(fts_doc.get("text", ""))
        item["vec_doc_length"] = len(vec_doc.get("text", ""))
        index_buffer.append(item)

    return {
        "scan_buffer_size": len(fast_buffer),
        "index_buffer": index_buffer,
    }


def get_search_subject_hash(meta_data: str, filepath: str) -> str:
    hasher = hashlib.sha1()
    hasher.update(meta_data.encode("utf-8"))
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            hasher.update(chunk)
    return hasher.hexdigest()


def augment_head(filename: str) -> str:
    filename_keywords = re.sub(r"[_\-.]+", " ", filename).strip()
    if filename_keywords == filename:
        return filename
    return f"{filename}\n{filename_keywords}"


def meta_scan(state_manager, abs_filepath, virtual_path, scan_start_time):
    probe_result = probe_file(abs_filepath)
    if probe_result is None:
        return False

    try:
        stat = os.stat(abs_filepath)
        mtime = int(stat.st_mtime)
    except OSError:
        # File might have been deleted since os.walk
        return False

    # Check state with virtual_path
    state = state_manager.get_file_state(virtual_path)
    if state and state["mtime"] == mtime:
        # the file hasn't changed (will be pushed to the fast_buffer)
        return None

    parse_result = parse_file(abs_filepath)
    if parse_result is None:
        return False

    # Lookup up-to-date tags from state DB using virtual_path
    path_tags = state_manager.get_path_tags(virtual_path)
    auto_tags = [
        f"[filename:{parse_result['filename']}]",
        f"[ext:{parse_result['ext']}]",
    ]
    tags = list(set(path_tags + auto_tags))
    tags.sort()  # Ensure consistent ordering for hash stability
    tags_line = "".join(tags)

    # Hash still needs abs_filepath to read file contents
    hash = get_search_subject_hash(tags_line, abs_filepath)

    # Update Postgres state tracking with virtual_path
    pre_existing = bool(state_manager.get_paths_by_hash(hash))
    state_manager.upsert_file_state(virtual_path, hash, mtime, scan_start_time)

    # Check if hash already exists in Postgres (via StateManager's index)
    if not pre_existing:
        parsed_text = parse_result["text"]
        # Reject NUL-containing text before it can invalidate the whole batch.
        # Oversized bodies are omitted, bounding this scan to 64 MiB.
        if parsed_text and "\x00" in parsed_text:
            return False
        body = parsed_text.strip() if parsed_text else ""
        filename = parse_result["filename"]
        head = augment_head(filename)
        fts_text = head if not body else f"{head}\n\n{body}"
        vec_text = body
        info = dict(filepath=virtual_path)
        return (
            # for fulltext search: filename head + parsed content
            dict(hash=hash, text=fts_text, tags=tags, info=info, mtime=mtime),
            # for vector search: parsed content only
            dict(hash=hash, text=vec_text, tags=tags, info=info, mtime=mtime),
        )
    return False


def flush_index_buffer(buffer, engine_manager, state_manager):
    try:
        engine_manager.insert_semantic_docs(
            [vec_doc for _, vec_doc in buffer if vec_doc["text"]]
        )
    except psycopg.DataError:
        # PostgreSQL validates the batch; discard it on invalid text instead of
        # complicating the normal batch path with per-document retries.
        buffer.clear()
        return 0

    engine_manager.insert_keywords_docs([fts_doc for fts_doc, _ in buffer])
    state_manager.record_indexed_time([
        (fts_doc["hash"], bool(vec_doc["text"]))
        for fts_doc, vec_doc in buffer
    ])

    indexed_count = len(buffer)
    buffer.clear()
    return indexed_count


def bfs_files(target_dir, virtual_prefix, stop_dirs):
    target_dir = os.path.abspath(target_dir)
    queue = deque([target_dir])
    while queue:
        root = queue.popleft()
        try:
            with os.scandir(root) as it:
                sub_dirs = []
                for entry in it:
                    abs_filepath = os.path.abspath(entry.path)

                    in_stop_dir = any(stop_dir in abs_filepath for stop_dir in stop_dirs)
                    if in_stop_dir:
                        continue

                    if entry.is_dir(follow_symlinks=False):
                        sub_dirs.append(entry.path)
                        continue
                    if not entry.is_file(follow_symlinks=False):
                        continue
                    if entry.name in STOP_FILENAMES or entry.name.lower().endswith(STOP_SUFFIXES):
                        continue

                    # Create a consistent virtual path (e.g. /doc1.md)
                    virtual_path = abs_filepath[len(target_dir):]
                    if not virtual_path.startswith("/"):
                        virtual_path = "/" + virtual_path
                    if virtual_prefix:
                        virtual_path = virtual_prefix + virtual_path

                    yield abs_filepath, virtual_path

                queue.extend(sub_dirs)
        except OSError:
            continue


def index_directory(
    target_dir: str,
    db_conn_info: str,
    virtual_prefix: str = "",
    fast_buffer_update_cycles: int = 1000,
    # Each buffered doc holds up to ext_parser.MAX_TEXT_CHARS twice (FTS + vector),
    # so this also caps the buffered text size.
    slow_buffer_update_cycles: int = 10,
    stop_dirs=DEFAULT_STOP_DIRS,
):
    target_dir = os.path.abspath(target_dir)
    scan_start_time = int(time.time())
    print(f"Starting index of {target_dir} at {scan_start_time}")

    state_manager = StateManager(db_conn_info=db_conn_info)
    engine_manager = EngineManager(
        db_conn_info=db_conn_info,
        fts_url=os.environ.get("FTS_URL", "http://127.0.0.1:8080"),
    )

    print(f"\nPhase 1: Meta-Scan and Indexing ...")
    new_files = 0
    for abs_filepath, virtual_path in bfs_files(target_dir, virtual_prefix, stop_dirs):

        to_be_indexed = meta_scan(state_manager, abs_filepath, virtual_path, scan_start_time)

        if to_be_indexed is False:
            continue
        elif to_be_indexed is None:
            fast_buffer.append(virtual_path)
            if len(fast_buffer) >= fast_buffer_update_cycles:
                state_manager.update_last_seen(fast_buffer, scan_start_time)
                fast_buffer.clear()
        else:
            print(f"[added to index queue] {virtual_path}", flush=True)
            slow_buffer.append(to_be_indexed)
            if len(slow_buffer) >= slow_buffer_update_cycles:
                new_files += flush_index_buffer(
                    slow_buffer, engine_manager, state_manager
                )

    # Flush remaining updates
    if fast_buffer:
        state_manager.update_last_seen(fast_buffer, scan_start_time)
    if slow_buffer:
        new_files += flush_index_buffer(slow_buffer, engine_manager, state_manager)

    print("\nPhase 2: Cleanup...")
    deleted_hash_count = 0
    for batch in state_manager.iter_orphaned_indexed_hashes(
        scan_start_time,
        path_prefix=virtual_prefix or None,
    ):
        deleted_hash_count += engine_manager.delete_by_hashes(batch)

    if deleted_hash_count > 0:
        print(
            f"  Deleted {deleted_hash_count} orphaned document hashes from Tantivy & Postgres."
        )

    # Prune ghost paths from Postgres state
    state_manager.remove_ghost_paths(scan_start_time, path_prefix=virtual_prefix or None)

    print("\nPhase 3: Optimizing Vector Index...")
    engine_manager.optimize_vector_index()

    print(f"\nTotal {new_files} new indexed files.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Local File Indexer")
    parser.add_argument("directory", type=str, nargs="?", help="Directory to index")
    parser.add_argument(
        "--db",
        type=str,
        default="dbname=postgres user=postgres",
        help="PostgreSQL connection string",
    )
    parser.add_argument(
        "--test-embed",
        type=str,
        help="Test embedding with a given text",
    )
    args = parser.parse_args()

    if args.directory:
        index_directory(args.directory, args.db)
    elif args.test_embed:
        vector = EngineManager.embedding(args.test_embed)
        print(f"Vector (first 10): {vector[:10]}...")
        print(f"Vector length: {len(vector)}")
    else:
        parser.print_help()
