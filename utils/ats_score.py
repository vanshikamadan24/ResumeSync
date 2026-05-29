from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------------

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

# ---------------------------------------------------------
# ATS SCORE FUNCTION
# ---------------------------------------------------------

def calculate_ats_score(
    resume_text,
    jd_text
):

    # Generate embeddings

    resume_embedding = model.encode(
        resume_text
    )

    jd_embedding = model.encode(
        jd_text
    )

    # Calculate semantic similarity

    similarity = cosine_similarity(
        [resume_embedding],
        [jd_embedding]
    )[0][0]

    # Convert to percentage

    ats_score = similarity * 100

    # Return rounded integer score

    return round(ats_score)