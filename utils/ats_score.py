import numpy as np
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from utils.parser import chunk_text
from utils.reranker import rerank_documents, get_default_cross_encoder

# ---------------------------------------------------------
# RAG + CROSS-ENCODER ATS SCORE FUNCTION
# ---------------------------------------------------------

def calculate_ats_score(
    resume_text,
    jd_text,
    embeddings=None,
    cross_encoder=None
):
    if embeddings is None:
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        
    if cross_encoder is None:
        cross_encoder = get_default_cross_encoder()

    # 1. Chunk resume and index in FAISS
    resume_chunks = chunk_text(resume_text, chunk_size=400, chunk_overlap=40)
    if not resume_chunks:
        return 0

    vector_store = FAISS.from_texts(
        resume_chunks,
        embeddings,
        distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT
    )

    # 2. Chunk job description into requirement snippets
    jd_chunks = chunk_text(jd_text, chunk_size=200, chunk_overlap=20)
    if not jd_chunks:
        return 0

    # Filter out boilerplate and very short chunks from job description to avoid skewing scores
    boilerplate_keywords = [
        "equal opportunity", "employer", "diversity", "inclusion", "race", "color", "religion",
        "sex", "sexual orientation", "gender identity", "national origin", "disability",
        "veteran status", "we offer", "competitive salary", "medical benefits", "dental", "vision",
        "401(k)", "401k", "paid time off", "pto", "holiday", "sick leave", "perks", "relocation assistance",
        "apply now", "how to apply", "about us", "our mission", "company profile", "equal opportunity employer"
    ]
    
    filtered_jd_chunks = []
    for chunk in jd_chunks:
        cleaned = chunk.strip().lower()
        if len(cleaned) < 40:
            continue
        is_boilerplate = False
        for kw in boilerplate_keywords:
            if kw in cleaned:
                is_boilerplate = True
                break
        if not is_boilerplate:
            filtered_jd_chunks.append(chunk)

    # Fall back to original chunks if everything was filtered out
    if not filtered_jd_chunks:
        filtered_jd_chunks = jd_chunks

    # 3. For each JD requirement: retrieve top 5 candidates, re-rank, and get best score
    scores = []
    for jd_chunk in filtered_jd_chunks:
        # Retrieve candidate documents (k=5)
        candidates = vector_store.similarity_search(jd_chunk, k=5)
        if candidates:
            # Re-rank candidates using the Cross-Encoder
            ranked_results = rerank_documents(
                query=jd_chunk,
                documents=candidates,
                cross_encoder=cross_encoder,
                top_n=1
            )
            if ranked_results:
                best_doc, score = ranked_results[0]
                scores.append(score)
    
    if not scores:
        return 0

    # Calculate average similarity score
    avg_similarity = np.mean(scores)
    
    # Calibrate average similarity from [0.1, 0.5] to a realistic [20, 95] range
    if avg_similarity <= 0.10:
        calibrated_score = avg_similarity * 200 # Maps 0.0 - 0.1 to 0 - 20
    else:
        # Maps 0.1 - 0.5 to 20 - 95
        calibrated_score = 20 + (avg_similarity - 0.10) / 0.40 * 75
        
    calibrated_score = min(100, max(0, calibrated_score))

    # Return rounded integer score
    return round(calibrated_score)