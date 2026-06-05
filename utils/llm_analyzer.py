from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.messages import HumanMessage
from utils.parser import chunk_text
from utils.prompts import rag_analysis_prompt
from utils.openrouter_llm import ChatOpenRouter
from utils.reranker import rerank_documents, get_default_cross_encoder

def analyze_resume(resume_text, jd_text, api_key, embeddings=None, cross_encoder=None, model_name="google/gemini-2.5-flash"):
    if embeddings is None:
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        
    if cross_encoder is None:
        cross_encoder = get_default_cross_encoder()

    # 1. Chunk resume and index in FAISS
    resume_chunks = chunk_text(resume_text, chunk_size=400, chunk_overlap=40)
    if not resume_chunks:
        return "Resume is empty or could not be parsed."

    vector_store = FAISS.from_texts(
        resume_chunks,
        embeddings,
        distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT
    )

    # 2. Chunk job description into requirement snippets
    jd_chunks = chunk_text(jd_text, chunk_size=200, chunk_overlap=20)
    if not jd_chunks:
        return "Job description is empty."

    # 3. Retrieve and re-rank relevant chunks from resume for each JD requirement
    retrieved_docs = []
    seen_contents = set()
    for jd_chunk in jd_chunks:
        # Get top 5 candidates
        candidates = vector_store.similarity_search(jd_chunk, k=5)
        if candidates:
            # Re-rank and take top 2
            ranked_results = rerank_documents(
                query=jd_chunk,
                documents=candidates,
                cross_encoder=cross_encoder,
                top_n=2
            )
            for doc, score in ranked_results:
                # Deduplicate by content
                if doc.page_content not in seen_contents:
                    seen_contents.add(doc.page_content)
                    retrieved_docs.append(doc.page_content)

    # Combine retrieved chunks into context
    context = "\n---\n".join(retrieved_docs)

    # 4. Construct prompt and call ChatOpenRouter
    prompt_text = rag_analysis_prompt.format(
        full_resume=resume_text,
        context=context,
        jd=jd_text
    )

    try:
        # Use ChatOpenRouter with the specified model
        llm = ChatOpenRouter(
            api_key=api_key,
            model_name=model_name
        )
        response = llm.invoke([HumanMessage(content=prompt_text)])
        response_content = response.content.strip()

        # Default values
        ats_score = 0
        report = response_content

        # Parse score
        import re
        score_match = re.search(r"ATS_SCORE:\s*(\d+)", response_content, re.IGNORECASE)
        if score_match:
            try:
                ats_score = int(score_match.group(1))
                # Clean up response to get only the report
                lines = response_content.split("\n")
                # Remove the line containing ATS_SCORE
                for i, line in enumerate(lines):
                    if "ATS_SCORE" in line:
                        lines.pop(i)
                        break
                # If there's a divider next, remove it too
                if lines and (lines[0].strip() == "-----" or lines[0].strip() == "---"):
                    lines.pop(0)
                report = "\n".join(lines).strip()
            except Exception:
                pass
        else:
            # Fallback score if parsing fails
            from utils.ats_score import calculate_ats_score
            ats_score = calculate_ats_score(
                resume_text=resume_text,
                jd_text=jd_text,
                embeddings=embeddings,
                cross_encoder=cross_encoder
            )

        # Ensure score is within valid bounds
        ats_score = min(100, max(0, ats_score))
        return ats_score, report

    except Exception as e:
        return 0, f"Error during RAG analysis: {str(e)}"


def classify_document(text, expected_type, api_key, model_name="google/gemini-2.5-flash"):
    """
    Classifies if the text represents a 'resume' or a 'job description'.
    Returns True if it matches the expected type, False otherwise.
    """
    sample = text[:2000].strip()
    if not sample:
        return False

    if expected_type == "resume":
        prompt = f"""Analyze the following text and determine if it represents a professional resume, CV (Curriculum Vitae), or candidate profile.
Respond with ONLY the word 'YES' if it is a resume/CV/profile, or 'NO' if it is any other type of document (e.g. general article, recipe, code file, book, job description, etc.).

TEXT:
{sample}

Response:"""
    else:  # job description
        prompt = f"""Analyze the following text and determine if it represents a job description, job posting, or candidate role requirements.
Respond with ONLY the word 'YES' if it is a job description/posting/requirements list, or 'NO' if it is any other type of document (e.g. general article, recipe, resume, CV, book, etc.).

TEXT:
{sample}

Response:"""

    try:
        llm = ChatOpenRouter(
            api_key=api_key,
            model_name=model_name
        )
        response = llm.invoke([HumanMessage(content=prompt)])
        result = response.content.strip().upper()
        return "YES" in result
    except Exception as e:
        # Fallback to True if classification API fails to avoid blocking the user flow
        return True


