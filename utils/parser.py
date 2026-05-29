from langchain_community.document_loaders import PyPDFLoader

def extract_resume_text(pdf_path):
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    text = "\n".join(doc.page_content for doc in docs)

    return text

