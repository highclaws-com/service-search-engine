from fastembed import TextEmbedding

from emb_config import MODEL_CACHE_DIR, MODEL_NAME

# Initialize the FastEmbed model globally so it's loaded once and reused.
# FastEmbed is built for speed and runs on ONNX (NO PyTorch needed).
# "sentence-transformers/all-MiniLM-L6-v2" outputs 384-dimensional vectors.
_model = TextEmbedding(
    MODEL_NAME,
    cache_dir=MODEL_CACHE_DIR,
    local_files_only=True,
)


def emb_provider_api(provider, text):
    """
    Generate an embedding vector for a given text chunk using FastEmbed locally.
    Ignores the 'provider' configuration entirely since we are running locally.

    Returns:
    - vector: A list of floats (384 dimensions for all-MiniLM-L6-v2).
    - token_count: An estimated number of tokens (we default to 256 for this small model).
    """
    # model.embed returns a generator of numpy arrays, we convert the first to a python list
    vector_gen = _model.embed([text])
    vector = next(vector_gen).tolist()

    # 384 is the output dimension size of all-MiniLM-L6-v2
    # 256 is the max sequence length typically supported by this model
    return vector, 256
