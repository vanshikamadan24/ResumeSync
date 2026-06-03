import numpy as np
from sentence_transformers import CrossEncoder

_cross_encoder_instance = None

def get_default_cross_encoder():
    """Lazily load and cache the default CrossEncoder model."""
    global _cross_encoder_instance
    if _cross_encoder_instance is None:
        # ms-marco-MiniLM-L-6-v2 is a standard, lightweight, and very accurate model for re-ranking
        _cross_encoder_instance = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _cross_encoder_instance

def sigmoid(x):
    """Map raw Cross-Encoder logit scores to [0, 1] range."""
    return 1 / (1 + np.exp(-x))

def rerank_documents(query, documents, cross_encoder=None, top_n=3):
    """
    Re-ranks list of LangChain documents based on query using a Cross-Encoder.
    Returns a list of tuples: (Document, sigmoid_score)
    """
    if not documents:
        return []
    
    if cross_encoder is None:
        cross_encoder = get_default_cross_encoder()

    # Form query-passage pairs
    passages = [doc.page_content for doc in documents]
    pairs = [(query, passage) for passage in passages]

    # Predict scores (logits)
    scores = cross_encoder.predict(pairs)

    # Sort documents by scores descending
    scored_docs = []
    for doc, logit in zip(documents, scores):
        prob = float(sigmoid(logit))
        scored_docs.append((doc, prob))
        
    scored_docs.sort(key=lambda x: x[1], reverse=True)

    return scored_docs[:top_n]
