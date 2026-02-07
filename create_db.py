from langchain_community.embeddings import GPT4AllEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os
import shutil
from langchain_chroma import Chroma

DATA_PATH = "data_sources"
CHROMA_PATH = "chroma_new"

gpt4all_embeddings = GPT4AllEmbeddings(
    model_name="all-MiniLM-L6-v2.gguf2.f16.gguf",
    gpt4all_kwargs={"allow_download": "True"},
)

def create_vector_db():
    "Create vector DB from personal PDF files."
    documents = load_document()
    doc_chunks = split_text(documents)
    save_to_chroma(doc_chunks)


def load_document():
    documents = []
    for file in os.listdir(DATA_PATH):
        if file.lower().endswith(".pdf"):
            loader = PyPDFLoader(os.path.join(DATA_PATH, file))
            documents.extend(loader.load())
    return documents

def split_text(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=100,
        length_function=len,
        add_start_index=True,
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Split {len(documents)} documents into {len(chunks)} chunks.")
    return chunks


def save_to_chroma(chunks):
    #if os.path.exists(CHROMA_PATH):
    #    shutil.rmtree(CHROMA_PATH)

    Chroma.from_documents(
        documents=chunks,
        embedding=gpt4all_embeddings,
        persist_directory=CHROMA_PATH,   # ✅ اسم درست
    )

    print(f"Saved {len(chunks)} chunks to {CHROMA_PATH}")


if __name__ == "__main__":
    create_vector_db()