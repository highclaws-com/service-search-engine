import os
import threading
import re
from typing import List, Optional, Any
from contextlib import asynccontextmanager

from fastapi import FastAPI, BackgroundTasks, HTTPException, Path, Query
from pydantic import BaseModel, Field, validator
import uvicorn

from engine import EngineManager
from state import StateManager
from indexer import index_directory, get_indexer_progress

# Globals for engine and indexing state
engine: Optional[EngineManager] = None
state_mgr: Optional[StateManager] = None
is_indexing: bool = False
indexing_lock = threading.Lock()

# Configuration from environment variables
DB_CONN_INFO = os.environ["DB_CONN_INFO"]
FTS_URL = os.environ["FTS_URL"]
DATA_DIR = os.environ["DATA_DIR"]
# Keep this aligned with sandbox_mgr's disk-name validation. Python/Pydantic
# treat \w as Unicode-aware, so localized tutorial disk names are valid too.
VALID_WORKTREE_NAME_REGEX = re.compile(r"^[\w -]+$")


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine, state_mgr
    print(f"Initializing EngineManager with DB: {DB_CONN_INFO}, FTS: {FTS_URL}")
    engine = EngineManager(db_conn_info=DB_CONN_INFO, fts_url=FTS_URL)
    state_mgr = StateManager(db_conn_info=DB_CONN_INFO)
    yield


app = FastAPI(
    title="Search Engine API",
    description="Hybrid Search & Indexing Service",
    lifespan=lifespan,
)


class FtsSearchQuery(BaseModel):
    query: str = Field(default="", max_length=500)
    tags: Optional[List[str]] = Field(default=None, max_length=20)
    mtime_gte: Optional[int] = Field(default=None)
    mtime_lte: Optional[int] = Field(default=None)
    path_prefix: Optional[str] = Field(default=None, max_length=100)
    limit: int = Field(default=10, le=100)
    snippet_length: int = Field(default=200, le=1000)


class VecSearchQuery(BaseModel):
    query: str = Field(max_length=500)
    tags: Optional[List[str]] = Field(default=None, max_length=20)
    mtime_gte: Optional[int] = Field(default=None)
    mtime_lte: Optional[int] = Field(default=None)
    path_prefix: Optional[str] = Field(default=None, max_length=100)
    limit: int = Field(default=10, le=100)
    snippet_margin: int = Field(default=20, le=1000)


class HybridSearchQuery(BaseModel):
    query: str = Field(default="", max_length=500)
    tags: Optional[List[str]] = Field(default=None, max_length=20)
    mtime_gte: Optional[int] = Field(default=None)
    mtime_lte: Optional[int] = Field(default=None)
    path_prefix: Optional[str] = Field(default=None, max_length=100)
    limit: int = Field(default=10, le=100)
    snippet_margin: int = Field(default=20, le=1000)
    snippet_length: int = Field(default=200, le=1000)


@app.post("/api/v1/search/fts")
def search_fts(q: FtsSearchQuery):
    if engine is None:
        raise HTTPException(status_code=503, detail="Search engine not initialized")

    results = engine.search_fts(
        keyword_query=q.query,
        tags=q.tags,
        mtime_gte=q.mtime_gte,
        mtime_lte=q.mtime_lte,
        path_prefix=q.path_prefix,
        limit=q.limit,
        snippet_length=q.snippet_length,
    )
    return {"results": results}


@app.post("/api/v1/search/vec")
def search_vec(q: VecSearchQuery):
    if engine is None:
        raise HTTPException(status_code=503, detail="Search engine not initialized")

    # Generate embedding for the query
    try:
        query_vector = EngineManager.embedding(q.query)
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to generate embedding: {e}"
        )

    results = engine.search_vector(
        query_vector=query_vector,
        tags=q.tags,
        mtime_gte=q.mtime_gte,
        mtime_lte=q.mtime_lte,
        path_prefix=q.path_prefix,
        limit=q.limit,
        snippet_margin=q.snippet_margin,
    )
    return {"results": results}


@app.post("/api/v1/search/hybrid")
def search_hybrid(q: HybridSearchQuery):
    if engine is None:
        raise HTTPException(status_code=503, detail="Search engine not initialized")

    try:
        query_vector = EngineManager.embedding(q.query) if q.query else []
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to generate embedding: {e}"
        )

    results = engine.hybrid_search(
        query_vector=query_vector,
        keyword_query=q.query,
        tags=q.tags,
        mtime_gte=q.mtime_gte,
        mtime_lte=q.mtime_lte,
        path_prefix=q.path_prefix,
        limit=q.limit,
        snippet_margin=q.snippet_margin,
        snippet_length=q.snippet_length,
    )
    return {"results": results}


def run_index_task(target_dir: str, db_conn: str, virtual_prefix: str = ""):
    global is_indexing
    try:
        index_directory(target_dir, db_conn, virtual_prefix=virtual_prefix)
    except Exception as e:
        print(f"Indexing failed: {e}")
    finally:
        with indexing_lock:
            is_indexing = False
        print("Indexing task completed.")


def start_index(background_tasks: BackgroundTasks, worktree: Optional[str] = None):
    global is_indexing

    if worktree:
        target_dir = os.path.join(DATA_DIR, worktree)
        virtual_prefix = f"/{worktree}"
        data_root = os.path.realpath(DATA_DIR)
        target_root = os.path.realpath(target_dir)
        if target_root != data_root and not target_root.startswith(data_root.rstrip(os.sep) + os.sep):
            raise HTTPException(status_code=400, detail="Worktree must stay inside DATA_DIR")
        if not os.path.isdir(target_dir):
            raise HTTPException(status_code=400, detail="Worktree does not exist or is not a directory")
    else:
        target_dir = DATA_DIR
        virtual_prefix = ""

    with indexing_lock:
        if is_indexing:
            return get_status()
        is_indexing = True

    print(f"Starting background indexing task for {target_dir}")
    background_tasks.add_task(run_index_task, target_dir, DB_CONN_INFO, virtual_prefix)

    return get_status()


@app.post("/api/v1/index")
def trigger_full_index(background_tasks: BackgroundTasks):
    return start_index(background_tasks)


@app.post("/api/v1/index/{worktree}")
def trigger_scoped_index(
    background_tasks: BackgroundTasks,
    worktree: str = Path(
        min_length=1,
        max_length=100,
        pattern=VALID_WORKTREE_NAME_REGEX.pattern,
    ),
):
    return start_index(background_tasks, worktree=worktree)


class UpdateTagsRequest(BaseModel):
    path: str
    path_tags: List[str] = Field(max_length=3)
    force: bool = False

    @validator("path")
    def validate_path(cls, v):
        if not v.startswith("/"):
            raise ValueError("Path must be an absolute path starting with a slash.")
        v = os.path.normpath(v)
        return v

    @validator("path_tags", each_item=True)
    def validate_path_tag(cls, v):
        tag_name = v.strip().removeprefix("[").removesuffix("]")
        if not tag_name:
            raise ValueError("Tag cannot be empty")
        if len(tag_name) > 12:
            raise ValueError("Tag must be at most 12 characters")
        if not re.fullmatch(r"[a-z0-9-]+", tag_name):
            raise ValueError("Tag may only contain lowercase letters, numbers, and dashes")
        return f"[{tag_name}]"


@app.get("/api/v1/tags")
def lookup_tags(paths: List[str] = Query(default=[])):
    if state_mgr is None:
        raise HTTPException(status_code=503, detail="State manager not initialized")
    if len(paths) > 100:
        raise HTTPException(status_code=422, detail="At most 100 paths can be queried")
    return {"path_tags": state_mgr.get_path_tags_batched(paths)}


@app.put("/api/v1/tags")
def update_tags(req: UpdateTagsRequest):
    if state_mgr is None:
        raise HTTPException(status_code=503, detail="State manager not initialized")

    if not req.force:
        real_path = DATA_DIR.rstrip("/") + req.path
        if not os.path.isfile(real_path):
            raise HTTPException(status_code=400, detail="Path does not exist or is not a file")

    state_mgr.update_path_tags(req.path, req.path_tags)
    return {"status": "success", "message": "Tags updated", "path": req.path}


@app.get("/api/v1/status")
def get_status():
    status = {
        "is_indexing": is_indexing,
        "engine_ready": engine is not None,
        "indexer_progress": get_indexer_progress() if is_indexing else None,
        "scanned_files": 0,
        "indexed_files": 0
    }
    if state_mgr is not None:
        try:
            status.update(state_mgr.get_stats())
        except Exception as e:
            status["errmsg"] = str(e)
    return status


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
