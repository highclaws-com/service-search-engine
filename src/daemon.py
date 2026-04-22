import os
import threading
from typing import List, Optional, Any
from contextlib import asynccontextmanager

from fastapi import FastAPI, BackgroundTasks, HTTPException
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


def run_index_task(target_dir: str, db_conn: str):
    global is_indexing
    try:
        index_directory(target_dir, db_conn)
    except Exception as e:
        print(f"Indexing failed: {e}")
    finally:
        with indexing_lock:
            is_indexing = False
        print("Indexing task completed.")


@app.post("/api/v1/index_all")
def trigger_index(background_tasks: BackgroundTasks):
    global is_indexing

    with indexing_lock:
        if is_indexing:
            indexer_progress = get_indexer_progress()
            return {
                "status": "indexing",
                "progress": indexer_progress,
            }
        is_indexing = True

    print(f"Starting background indexing task for {DATA_DIR}")
    background_tasks.add_task(run_index_task, DATA_DIR, DB_CONN_INFO)

    return {
        "status": "ok",
        "message": "Background indexing started",
    }


class PathsRequest(BaseModel):
    paths: List[str] = Field(max_length=100)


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


@app.post("/api/v1/tags/lookup")
def lookup_tags(req: PathsRequest):
    if state_mgr is None:
        raise HTTPException(status_code=503, detail="State manager not initialized")
    return {"path_tags": state_mgr.get_path_tags_batched(req.paths)}


@app.post("/api/v1/tags/update")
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
    return {"is_indexing": is_indexing, "engine_ready": engine is not None}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
