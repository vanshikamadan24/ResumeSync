import numpy as np
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from utils.parser import chunk_text

# ---------------------------------------------------------
# RAG-BASED ATS SCORE FUNCTION
# ---------------------------------------------------------

def calculate_ats_score(
    resume_text,
    jd_text,
    embeddings=None
):
    if embeddings is None:
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # 1. Chunk resume and index in InMemoryVectorStore
    resume_chunks = chunk_text(resume_text, chunk_size=400, chunk_overlap=40)
    if not resume_chunks:
        return 0

    vector_store = InMemoryVectorStore(embeddings)
    vector_store.add_texts(resume_chunks)

    # 2. Chunk job description into requirement snippets
    jd_chunks = chunk_text(jd_text, chunk_size=200, chunk_overlap=20)
    if not jd_chunks:
        return 0

    # 3. For each JD requirement, find the best matching resume chunk and score
    scores = []
    for jd_chunk in jd_chunks:
        results = vector_store.similarity_search_with_score(jd_chunk, k=1)
        if results:
            doc, similarity = results[0]
            # Clip similarity between 0 and 1
            similarity = max(0.0, min(1.0, similarity))
            scores.append(similarity)
    
    if not scores:
        return 0

    # Calculate average similarity score
    avg_similarity = np.mean(scores)
    
    # Scale score to percentage
    ats_score = avg_similarity * 100

    # Return rounded integer score
    return round(ats_score)