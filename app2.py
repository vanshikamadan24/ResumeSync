import streamlit as st
import tempfile
import requests
import os
from dotenv import load_dotenv

# Load default environment variables
load_dotenv()

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.messages import HumanMessage
from utils.parser import extract_resume_text, extract_text_from_file, chunk_text
from utils.ats_score import calculate_ats_score
from utils.llm_analyzer import analyze_resume
from utils.openrouter_llm import ChatOpenRouter
from utils.reranker import rerank_documents

@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

@st.cache_resource
def get_cross_encoder():
    from sentence_transformers import CrossEncoder
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="ResumeSync",
    page_icon="🔵",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=DM+Serif+Display:ital@0;1&display=swap');

/* ---- Base ---- */

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    color: #0D1B2A;
}

/* ---- Page Background ---- */

.main {
    background-color: #F0F4FA;
}

/* ---- Sidebar ---- */

section[data-testid="stSidebar"] {
    background-color: #1B3A6B;
    border-right: 1px solid #163060;
}

section[data-testid="stSidebar"] .stMarkdown h1 {
    font-family: 'DM Serif Display', serif;
    font-size: 22px;
    font-weight: 400;
    color: #FFFFFF;
    letter-spacing: -0.3px;
    margin-bottom: 24px;
}

section[data-testid="stSidebar"] .stMarkdown h3 {
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    color: #FFFFFF;
    margin-top: 20px;
    margin-bottom: 8px;
}

section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] .stMarkdown li {
    font-size: 13px;
    color: #FFFFFF;
    line-height: 1.65;
}

section[data-testid="stSidebar"] hr {
    border: none;
    border-top: 1px solid #2D528F;
    margin: 20px 0;
}

/* Sidebar input labels */
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] .stTextInput label,
section[data-testid="stSidebar"] .stFileUploader label {
    color: #7AAEE8 !important;
}

/* Sidebar text inputs */
section[data-testid="stSidebar"] .stTextInput input {
    background-color: #163060 !important;
    border: 1px solid #2D528F !important;
    color: #FFFFFF !important;
}

section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
    background-color: #163060 !important;
    border: 1.5px dashed #2D528F !important;
}

section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] p,
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] span {
    color: #C5D8F0 !important;
}

/* ---- Main Container ---- */

.block-container {
    padding-top: 3rem;
    padding-left: 4rem;
    padding-right: 4rem;
    max-width: 1080px;
}

/* ---- Hero ---- */

.hero-eyebrow {
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    color: #1565C0;
    margin-bottom: 12px;
}

.hero-title {
    font-family: 'DM Serif Display', serif;
    font-size: 58px;
    font-weight: 400;
    color: #0D1B2A;
    line-height: 1.08;
    letter-spacing: -1.5px;
    margin-bottom: 16px;
}

.hero-title em {
    font-style: italic;
    color: #1565C0;
}

.hero-subtitle {
    font-size: 16px;
    color: #2C4A6E;
    line-height: 1.7;
    margin-bottom: 40px;
    max-width: 560px;
    font-weight: 300;
}

.hero-divider {
    height: 1px;
    background: #B8CCE8;
    margin: 32px 0;
}

/* ---- Primary Button ---- */

.stButton > button {
    background-color: #1565C0 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 6px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 14px !important;
    font-weight: 500 !important;
    letter-spacing: 0.2px !important;
    padding: 0.65em 1.8em !important;
    height: auto !important;
    transition: background 0.15s ease !important;
}

.stButton > button:hover {
    background-color: #0D47A1 !important;
}

/* ---- Text Area ---- */

.stTextArea textarea {
    border-radius: 6px !important;
    border: 1px solid #90B4D8 !important;
    background-color: #FFFFFF !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 14px !important;
    color: #0D1B2A !important;
    line-height: 1.65 !important;
}

.stTextArea textarea:focus {
    border-color: #1565C0 !important;
    box-shadow: 0 0 0 2px rgba(21,101,192,0.15) !important;
}

.stTextArea label {
    font-size: 12px !important;
    font-weight: 600 !important;
    letter-spacing: 0.8px !important;
    text-transform: uppercase !important;
    color: #2C4A6E !important;
}

/* ---- Text Input ---- */

.stTextInput input {
    border-radius: 6px !important;
    border: 1px solid #90B4D8 !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 14px !important;
    color: #0D1B2A !important;
}

.stTextInput input:focus {
    border-color: #1565C0 !important;
    box-shadow: 0 0 0 2px rgba(21,101,192,0.15) !important;
}

.stTextInput label {
    font-size: 12px !important;
    font-weight: 600 !important;
    letter-spacing: 0.8px !important;
    text-transform: uppercase !important;
    color: #2C4A6E !important;
}

/* ---- File Uploader ---- */

.stFileUploader label {
    font-size: 12px !important;
    font-weight: 600 !important;
    letter-spacing: 0.8px !important;
    text-transform: uppercase !important;
    color: #2C4A6E !important;
}

[data-testid="stFileUploaderDropzone"] {
    border: 1.5px dashed #90B4D8 !important;
    border-radius: 6px !important;
    background-color: #FFFFFF !important;
}

/* ---- Tabs ---- */

.stTabs [data-baseweb="tab-list"] {
    gap: 0px;
    border-bottom: 1px solid #B8CCE8;
    background: transparent;
}

.stTabs [data-baseweb="tab"] {
    font-family: 'DM Sans', sans-serif;
    font-size: 13px;
    font-weight: 500;
    color: #4A7BAF;
    letter-spacing: 0.2px;
    padding: 10px 20px;
    border-bottom: 2px solid transparent;
    background: transparent;
}

.stTabs [aria-selected="true"] {
    color: #1565C0 !important;
    border-bottom: 2px solid #1565C0 !important;
    background: transparent !important;
}

/* ---- Metric ---- */

[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #B8CCE8;
    border-radius: 8px;
    padding: 20px 22px !important;
}

[data-testid="stMetricLabel"] {
    font-size: 11px !important;
    font-weight: 600 !important;
    letter-spacing: 1px !important;
    text-transform: uppercase !important;
    color: #2C4A6E !important;
}

[data-testid="stMetricValue"] {
    font-family: 'DM Serif Display', serif !important;
    font-size: 42px !important;
    font-weight: 400 !important;
    color: #1565C0 !important;
    letter-spacing: -1px !important;
}

/* ---- Info Box ---- */

[data-testid="stInfo"] {
    background-color: #E3EEF9 !important;
    border: 1px solid #90B4D8 !important;
    border-left: 3px solid #1565C0 !important;
    border-radius: 0 6px 6px 0 !important;
    color: #0D1B2A !important;
    font-size: 13px !important;
    line-height: 1.65 !important;
}

/* ---- Containers with border ---- */

[data-testid="stVerticalBlockBorderWrapper"] > div {
    border: 1px solid #B8CCE8 !important;
    border-radius: 8px !important;
    background-color: #FFFFFF !important;
}

/* ---- Subheader / headings ---- */

.stMarkdown h2, h2 {
    font-family: 'DM Serif Display', serif;
    font-size: 24px;
    font-weight: 400;
    color: #0D1B2A;
    letter-spacing: -0.4px;
    margin-bottom: 16px;
}

.stMarkdown h3, h3 {
    font-size: 13px;
    font-weight: 600;
    letter-spacing: 0.6px;
    color: #0D1B2A;
}

/* Ensure all body markdown text is dark and readable */
.stMarkdown p, .stMarkdown li, .stMarkdown span {
    color: #0D1B2A !important;
}

/* ---- Progress Bar ---- */

.stProgress > div > div {
    background-color: #1565C0 !important;
    border-radius: 2px !important;
    height: 3px !important;
}

.stProgress > div {
    background-color: #B8CCE8 !important;
    border-radius: 2px !important;
    height: 3px !important;
}

/* ---- Spinner ---- */

.stSpinner > div {
    border-top-color: #1565C0 !important;
}

/* ---- Chat Box ---- */

.chat-box {
    background: #FFFFFF;
    border: 1px solid #B8CCE8;
    border-radius: 8px;
    padding: 20px 24px;
    margin-top: 14px;
    font-size: 14px;
    line-height: 1.7;
    color: #0D1B2A;
}

.chat-box strong {
    font-size: 10px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1.2px;
    color: #2C4A6E;
    display: block;
    margin-bottom: 10px;
}

/* ---- Warnings ---- */

[data-testid="stAlert"] {
    border-radius: 6px !important;
    font-size: 13px !important;
}

/* ---- Hide Footer ---- */

footer {
    visibility: hidden;
}

/* ---- Hide Streamlit menu ---- */

#MainMenu {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.markdown("# ResumeSync")

st.sidebar.markdown("### Settings")

api_key = st.sidebar.text_input(
    "OpenRouter API Key",
    value=os.getenv("OPENROUTER_API_KEY", ""),
    type="password"
)

model_name = st.sidebar.selectbox(
    "Select AI Model",
    options=[
        "openrouter/free",
        "google/gemini-2.5-flash",
        "meta-llama/llama-3-8b-instruct:free",
        "google/gemma-2-9b-it:free",
        "openai/gpt-4o-mini",
        "openai/gpt-oss-20b:free"
    ],
    index=0
)

uploaded_file = st.sidebar.file_uploader(
    "Upload Resume PDF",
    type=["pdf"]
)

st.sidebar.markdown("---")

st.sidebar.markdown("""
### Vanshika Madan

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=flat&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/vanshika-madan-vm2409)
[![GitHub](https://img.shields.io/badge/GitHub-FFFFFF?style=flat&logo=github&logoColor=black)](https://github.com/vanshikamadan24)
""")

# =========================================================
# HERO SECTION
# =========================================================

st.markdown("""
<div class="hero-eyebrow">Resume Intelligence</div>
<div class="hero-title">Resume Analysis<br><em>Made Simple.</em></div>
<div class="hero-subtitle">
Upload a job description, upload your resume, and get a semantic ATS score with AI-powered suggestions to help you stand out.
</div>
<div class="hero-divider"></div>
""", unsafe_allow_html=True)

# =========================================================
# JOB DESCRIPTION
# =========================================================

uploaded_jd = st.file_uploader(
    "Upload Job Description (PDF or TXT)",
    type=["pdf", "txt"]
)

# =========================================================
# SESSION STATE
# =========================================================

if "resume_text" not in st.session_state:
    st.session_state.resume_text = ""

if "job_description" not in st.session_state:
    st.session_state.job_description = ""

if "analysis_generated" not in st.session_state:
    st.session_state.analysis_generated = False

if "ats_score" not in st.session_state:
    st.session_state.ats_score = 0

if "analysis" not in st.session_state:
    st.session_state.analysis = ""

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "assistant_question" not in st.session_state:
    st.session_state.assistant_question = ""

if "assistant_answer" not in st.session_state:
    st.session_state.assistant_answer = ""

# =========================================================
# ANALYZE BUTTON
# =========================================================

if st.button("Generate Analysis"):

    if not api_key:
        st.warning("Please enter your OpenRouter API key.")

    elif not uploaded_file:
        st.warning("Please upload a resume PDF.")

    elif not uploaded_jd:
        st.warning("Please upload a job description (PDF or TXT).")

    else:

        with st.spinner("Analyzing Resume using RAG..."):

            # =========================================================
            # SAVE TEMP FILES
            # =========================================================

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".pdf"
            ) as tmp_file:
                tmp_file.write(uploaded_file.read())
                pdf_path = tmp_file.name

            jd_suffix = ".pdf" if uploaded_jd.name.lower().endswith(".pdf") else ".txt"
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=jd_suffix
            ) as tmp_jd_file:
                tmp_jd_file.write(uploaded_jd.read())
                jd_path = tmp_jd_file.name

            try:
                # =========================================================
                # EXTRACT RESUME & JD TEXT
                # =========================================================
                resume_text = extract_resume_text(pdf_path)
                job_description = extract_text_from_file(jd_path)

                # =========================================================
                # VALIDATE DOCUMENT TYPES
                # =========================================================
                from utils.llm_analyzer import classify_document

                is_resume = classify_document(resume_text, "resume", api_key, model_name)
                if not is_resume:
                    st.error("The uploaded resume does not appear to be a valid resume or CV. Please upload a suitable resume document.")
                    st.stop()

                is_jd = classify_document(job_description, "job description", api_key, model_name)
                if not is_jd:
                    st.error("The uploaded job description does not appear to be a valid job description. Please upload a suitable job description document.")
                    st.stop()

                st.session_state.resume_text = resume_text
                st.session_state.job_description = job_description
            finally:
                # Clean up temporary files
                try:
                    os.remove(pdf_path)
                except Exception:
                    pass
                try:
                    os.remove(jd_path)
                except Exception:
                    pass

            # =========================================================
            # LOAD EMBEDDINGS & INDEX CHUNKS
            # =========================================================
            embeddings = get_embeddings()
            cross_encoder = get_cross_encoder()
            resume_chunks = chunk_text(resume_text, chunk_size=400, chunk_overlap=40)
            
            if resume_chunks:
                vector_store = FAISS.from_texts(
                    resume_chunks,
                    embeddings,
                    distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT
                )
            else:
                vector_store = None
            st.session_state.vector_store = vector_store

            # =========================================================
            # AI ANALYSIS & ATS SCORE (RAG)
            # =========================================================

            ats_score, analysis = analyze_resume(
                resume_text,
                job_description,
                api_key,
                embeddings=embeddings,
                cross_encoder=cross_encoder,
                model_name=model_name
            )
            st.session_state.ats_score = ats_score
            st.session_state.analysis = analysis
            st.session_state.analysis_generated = True

            # Reset chat assistant history for new analysis
            st.session_state.assistant_question = ""
            st.session_state.assistant_answer = ""

# =========================================================
# DISPLAY RESULTS
# =========================================================

if st.session_state.analysis_generated:

    # =========================================================
    # VIEW PARSED JOB DESCRIPTION
    # =========================================================
    if st.session_state.job_description:
        with st.expander("View Uploaded Job Description"):
            st.text(st.session_state.job_description)

    # =========================================================
    # TABS
    # =========================================================

    tab1, tab2 = st.tabs([
        "Analysis Report",
        "Resume Assistant"
    ])

    # =========================================================
    # TAB 1 — ANALYSIS REPORT
    # =========================================================

    with tab1:

        ats_score = st.session_state.ats_score
        analysis = st.session_state.analysis

        # ---------------------------------------------------------
        # SCORE STATUS
        # ---------------------------------------------------------

        if ats_score >= 80:
            score_label = "Strong Match"
            score_color = "green"

        elif ats_score >= 60:
            score_label = "Moderate Match"
            score_color = "orange"

        else:
            score_label = "Needs Improvement"
            score_color = "red"

        # ---------------------------------------------------------
        # TOP SECTION
        # ---------------------------------------------------------

        col1, col2 = st.columns([1.2, 2])

        with col1:

            st.metric(
                label="ATS Compatibility Score",
                value=f"{ats_score}%"
            )

            st.progress(
                int(ats_score)
            )

            st.markdown(
                f"### :{score_color}[{score_label}]"
            )

        with col2:

            st.info("""
This ATS score is calculated using semantic similarity between the resume and job description.
""")

        st.markdown("<br>", unsafe_allow_html=True)

        # ---------------------------------------------------------
        # QUICK INSIGHTS
        # ---------------------------------------------------------

        insight1, insight2, insight3 = st.columns(3)

        with insight1:

            with st.container(border=True):

                st.markdown("**MATCH TYPE**")
                st.markdown("Semantic Similarity (RAG)")

        with insight2:

            with st.container(border=True):

                st.markdown("**OPTIMIZATION**")
                st.markdown("AI-Enhanced RAG")

        with insight3:

            with st.container(border=True):

                st.markdown("**ENGINE**")
                st.markdown("OpenRouter AI")

        st.markdown("<br>", unsafe_allow_html=True)

        # ---------------------------------------------------------
        # ANALYSIS SECTION
        # ---------------------------------------------------------

        with st.container(border=True):

            st.markdown("#### Analysis Report")
            st.markdown("<hr style='border:none;border-top:1px solid #B8CCE8;margin:12px 0 20px'>", unsafe_allow_html=True)
            st.markdown(analysis)

    # =========================================================
    # TAB 2 — CHAT ASSISTANT
    # =========================================================

    with tab2:

        st.markdown("#### Ask the Resume Assistant")

        user_question = st.text_input(
            "Ask anything about your resume",
            key="user_question_input"
        )

        if st.button("Ask Assistant"):

            if user_question:

                if st.session_state.vector_store is not None:
                    with st.spinner("Searching resume and generating answer..."):
                        # RAG: Retrieve candidate chunks (k=10) and re-rank with Cross-Encoder (top_n=3)
                        cross_encoder = get_cross_encoder()
                        candidates = st.session_state.vector_store.similarity_search(user_question, k=10)
                        ranked_results = rerank_documents(
                            query=user_question,
                            documents=candidates,
                            cross_encoder=cross_encoder,
                            top_n=3
                        )
                        context = "\n---\n".join(doc.page_content for doc, score in ranked_results)

                        prompt = f"""
You are a professional AI Resume Assistant.

Answer the user's question based on the candidate's full resume text, the retrieved semantically relevant sections, and the job description.

CANDIDATE'S FULL RESUME:
{st.session_state.resume_text}

RETRIEVED RESUME SECTIONS (SEMANTICALLY RELEVANT):
{context}

JOB DESCRIPTION:
{st.session_state.job_description}

QUESTION:
{user_question}

Rules:
- You are strictly restricted to answering questions about the candidate's resume, their background, experience, education, skills, projects, and suitability for the job description.
- Do NOT answer general knowledge, off-topic, or unrelated questions (e.g. "what is the capital of India", general programming questions, storytelling, math puzzles, etc.).
- If the question is not related to the candidate's resume or career profile, reply politely stating: "I am sorry, but as a dedicated Resume Assistant, I can only answer questions directly related to this candidate's resume and qualifications."
- Do not make up or hallucinate any details not present in the resume.
"""

                        try:
                            llm = ChatOpenRouter(
                                api_key=api_key,
                                model_name=model_name
                            )
                            response = llm.invoke([HumanMessage(content=prompt)])
                            answer = response.content

                            # Update session state to display persistence
                            st.session_state.assistant_question = user_question
                            st.session_state.assistant_answer = answer
                        except Exception as e:
                            st.error(f"Error answering question: {str(e)}")
                else:
                    st.warning("Vector store is not initialized. Please click Generate Analysis first.")

        # Render chat assistant results if available
        if st.session_state.assistant_answer:
            st.markdown(f"""
<div class="chat-box">
<strong>Question</strong><br><br>
{st.session_state.assistant_question}
</div>
""", unsafe_allow_html=True)

            st.markdown(f"""
<div class="chat-box">
<strong>Assistant</strong><br><br>
{st.session_state.assistant_answer}
</div>
""", unsafe_allow_html=True)