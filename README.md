# Search Engine for Local Files

A Python-based Hybrid Search API Daemon leveraging `pgvector` for vector embeddings and `tantivy` for full-text search.

## Quick Start

You can configure the test environment by exporting environment variables before running the `docker-compose` command:

- `TEST_ROOT`: Specifies the local directory to mount to the daemon's `/data` directory (Default: `./test_data`). This is useful for providing data to the daemon.
- `EMBED_DIM`: Configures the dimension of the embeddings (Default: `384`).

**Example mapping a custom data directory:**

```bash
TEST_ROOT=/path/to/my/local/data docker-compose -f docker-compose-test.yml up --build
```

## Dependencies

The image installs from the hashed `requirements.lock`. After editing `requirements.txt`, regenerate it:

```bash
uv pip compile requirements.txt --python-version 3.12 \
  --python-platform x86_64-manylinux_2_28 --generate-hashes -o requirements.lock
```
