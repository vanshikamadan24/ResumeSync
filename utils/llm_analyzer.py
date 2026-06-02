from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.messages import HumanMessage
from utils.parser import chunk_text
from utils.prompts import rag_analysis_prompt
from utils.openrouter_llm import ChatOpenRouter

def analyze_resume(resume_text, jd_text, api_key, embeddings=None):
    if embeddings is None:
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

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

    # 3. Retrieve relevant chunks from resume for each JD requirement
    retrieved_docs = []
    seen_contents = set()
    for jd_chunk in jd_chunks:
        results = vector_store.similarity_search(jd_chunk, k=1)
        for doc in results:
            if doc.page_content not in seen_contents:
                seen_contents.add(doc.page_content)
                retrieved_docs.append(doc.page_content)

    # Combine retrieved chunks into context
    context = "\n---\n".join(retrieved_docs)

    # 4. Construct prompt and call ChatOpenRouter
    prompt_text = rag_analysis_prompt.format(
        context=context,
        jd=jd_text
    )

    try:
        # Use ChatOpenRouter with the same model as in original code
        llm = ChatOpenRouter(
            api_key=api_key,
            model_name="openai/gpt-oss-20b:free"
        )
        response = llm.invoke([HumanMessage(content=prompt_text)])
        return response.content
    except Exception as e:
        return f"Error during RAG analysis: {str(e)}"
