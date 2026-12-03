import numpy as np

_INDEX_MODEL = None
_INDEX_MODEL_FAILED = False

def _texts(title: str, summary: str, tags: str) -> str:
    return f"{title}. {summary}. Tags: {tags}"

def embed(texts: list[str]) -> np.ndarray:
    """Use a local sentence-transformer if installed; otherwise TF-IDF is the fallback."""
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")
        return np.asarray(model.encode(texts, normalize_embeddings=True))
    except ImportError:
        from sklearn.feature_extraction.text import TfidfVectorizer
        matrix = TfidfVectorizer(ngram_range=(1,2), stop_words="english").fit_transform(texts)
        dense = matrix.toarray().astype(float)
        norms = np.linalg.norm(dense, axis=1, keepdims=True)
        return dense / np.maximum(norms, 1e-12)

def cosine_scores(query: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    q = query / max(float(np.linalg.norm(query)), 1e-12)
    c = candidates / np.maximum(np.linalg.norm(candidates, axis=1, keepdims=True), 1e-12)
    return c @ q


def embed_index_vectors(texts: list[str]) -> tuple[np.ndarray, str]:
    """Return stable, persistable vectors and the backend identifier.

    SentenceTransformer vectors are preferred. If the optional package/model is
    unavailable (including in offline installs), a fixed-dimensional hashing
    vectorizer keeps query and indexed evidence in the same feature space.
    """
    global _INDEX_MODEL, _INDEX_MODEL_FAILED
    if not _INDEX_MODEL_FAILED:
        try:
            if _INDEX_MODEL is None:
                from sentence_transformers import SentenceTransformer
                _INDEX_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
            vectors = np.asarray(
                _INDEX_MODEL.encode(texts, normalize_embeddings=True), dtype=np.float32
            )
            return vectors, "sentence-transformers:all-MiniLM-L6-v2"
        except Exception:
            # Keep verification usable in offline environments or when optional
            # model weights are not installed; report the backend in the index.
            _INDEX_MODEL_FAILED = True

    from sklearn.feature_extraction.text import HashingVectorizer
    vectorizer = HashingVectorizer(
        n_features=768, alternate_sign=False, norm="l2",
        ngram_range=(1, 2), stop_words="english",
    )
    matrix = vectorizer.transform(texts)
    return matrix.toarray().astype(np.float32), "sklearn-hashing-vectorizer-v1"
