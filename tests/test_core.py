from ssb_assistant.ingest import content_hash
from ssb_assistant.evaluate import normalize_label
from ssb_assistant.embeddings import embed, cosine_scores

def test_hash_is_deterministic():
    assert content_hash("2026-11-01", 3, "Headline", "Indian Express") == \
           content_hash("2026-11-01", 3, "Headline", "Indian Express")

def test_hash_changes_when_source_changes():
    assert content_hash("2026-11-01", 3, "Headline", "PIB") != \
           content_hash("2026-11-01", 3, "Headline", "MoD")

def test_label_normalization():
    assert normalize_label(" YES ") == "yes"
    assert normalize_label("unsure") == "unsure"

def test_embedding_similarity():
    vectors=embed(["India launches a satellite", "India launches a spacecraft"])
    scores=cosine_scores(vectors[0],vectors[1:])
    assert scores[0] > 0
