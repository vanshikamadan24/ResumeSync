from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def extract_resume_text(pdf_path):
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    text = "\n".join(doc.page_content for doc in docs)

    return text

def chunk_text(text, chunk_size=500, chunk_overlap=50):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " • ", " - ", " * ", " ", ""]
    )
    return splitter.split_text(text)

