from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def extract_resume_text(pdf_path):
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    text = "\n".join(doc.page_content for doc in docs)

    return text

def extract_text_from_file(file_path):
    if file_path.lower().endswith(".pdf"):
        loader = PyPDFLoader(file_path)
        docs = loader.load()
        return "\n".join(doc.page_content for doc in docs)
    elif file_path.lower().endswith(".txt"):
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    else:
        raise ValueError("Unsupported file format. Please upload a PDF or TXT file.")

def chunk_text(text, chunk_size=500, chunk_overlap=50):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " • ", " - ", " * ", " ", ""]
    )
    return splitter.split_text(text)


