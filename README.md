# ResumeSync - RAG-Powered ATS Resume Analyzer

## Overview

ResumeSync is an AI-powered Resume Analyzer that leverages Retrieval-Augmented Generation (RAG) to evaluate resumes against job descriptions. The application performs semantic matching between resume content and job requirements, generates ATS scores, identifies skill gaps, and provides actionable recommendations to improve resume quality.

The project combines vector search, embeddings, and Large Language Models (LLMs) to deliver more intelligent resume analysis than traditional keyword-based ATS systems.

---

## Features

### ATS Score Calculation

* Semantic similarity-based ATS scoring
* Matches resume content against job description requirements
* Generates an overall compatibility score

### AI-Powered Resume Analysis

* Resume summary generation
* ATS match analysis
* Missing skills detection
* Weak bullet point identification
* Keyword optimization suggestions
* Skill gap analysis
* Resume improvement recommendations

### RAG Pipeline

* Resume chunking and preprocessing
* Embedding generation using Sentence Transformers
* Vector search using FAISS
* Context retrieval based on job requirements
* LLM-powered analysis using OpenRouter

---

## Architecture

```text
Resume PDF
    │
    ▼
Text Extraction
    │
    ▼
Chunking
    │
    ▼
Embeddings (all-MiniLM-L6-v2)
    │
    ▼
FAISS Vector Store
    │
    ▼
Semantic Retrieval
    │
    ▼
Relevant Resume Context
    │
    ▼
OpenRouter LLM
    │
    ▼
ATS Analysis Report
```

---

## Tech Stack

### Frontend

* Streamlit

### AI & NLP

* LangChain
* HuggingFace Embeddings
* Sentence Transformers
* OpenRouter LLM API

### Vector Search

* FAISS

### Document Processing

* PyPDF

### Language

* Python

---

## Project Structure

```text
project/
│
├── app.py
│
├── utils/
│   ├── ats_score.py
│   ├── llm_analyzer.py
│   ├── parser.py
│   ├── prompts.py
│   └── openrouter_llm.py
│
├── requirements.txt
└── README.md
```

---

## How It Works

### Step 1: Resume Parsing

The uploaded PDF resume is extracted into plain text.

### Step 2: Chunking

The resume is split into smaller chunks using recursive text splitting.

### Step 3: Embedding Generation

Each chunk is converted into vector embeddings using:

```python
all-MiniLM-L6-v2
```

### Step 4: Vector Indexing

Embeddings are stored inside a FAISS vector database.

### Step 5: Semantic Retrieval

Each job description requirement is matched against the most relevant resume chunks.

### Step 6: ATS Score Generation

Semantic similarity scores are aggregated to generate an ATS match score.

### Step 7: AI Analysis

Retrieved resume context and job description are sent to an LLM through OpenRouter to generate detailed recommendations.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/resumesync.git
cd resumesync
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Run Locally

```bash
streamlit run app.py
```

---

## Environment Setup

Create a `.env` file:

```env
OPENROUTER_API_KEY=your_api_key_here
```

Or provide the API key directly through the application interface.

---
