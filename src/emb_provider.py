import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from emb_config import MODEL_DIR

# Load the ONNX model and tokenizer globally so they are loaded once and reused.
# "ibm-granite/granite-embedding-97m-multilingual-r2" outputs 384-dimensional vectors.
_tokenizer = Tokenizer.from_file(f"{MODEL_DIR}/tokenizer.json")
# Cap ONNX Runtime threads so background indexing doesn't saturate the host's CPUs
# (sandboxes may only have 2 vCPUs; leave at least one for everything else).
_session_options = ort.SessionOptions()
_session_options.intra_op_num_threads = 1
_session_options.inter_op_num_threads = 1
_session = ort.InferenceSession(f"{MODEL_DIR}/model.onnx", sess_options=_session_options)


def emb_provider_api(provider, text):
    """
    Generate an embedding vector for a given text chunk using ONNX Runtime locally.
    Ignores the 'provider' configuration entirely since we are running locally.

    Returns:
    - vector: A list of floats (384 dimensions for granite-embedding-97m-multilingual-r2).
    - token_count: The chunk size in tokens that callers should target (512).
    """
    encoding = _tokenizer.encode(text)
    (hidden,) = _session.run(None, {
        "input_ids": np.array([encoding.ids], dtype=np.int64),
        "attention_mask": np.array([encoding.attention_mask], dtype=np.int64),
    })

    # The first token's vector (CLS pooling), L2-normalized.
    pooled = hidden[0, 0]
    vector = (pooled / np.linalg.norm(pooled)).tolist()

    # 384 is the output dimension size of granite-embedding-97m-multilingual-r2
    # 512 is the chunk size the model was evaluated with (it accepts up to 32,768)
    return vector, 512
