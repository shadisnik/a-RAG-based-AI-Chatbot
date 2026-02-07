import os
from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_community.embeddings import GPT4AllEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

CHROMA_PATH = "chroma_new"

embeddings = GPT4AllEmbeddings(
    model = "all-MiniLM-L6-v2.gguf2.f16.gguf",
    gpt4all_kwargs={"allow_download":"True"}
)

db = Chroma(persist_directory=CHROMA_PATH , embedding_function=embeddings)

llm = ChatGoogleGenerativeAI(
    model = "gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)


while True:
    q = input("\n enter a question or exit:").strip()
    if q.lower() in ["exit","quit"]:
        break

    abbr = {
        "rag": "Retrieval-Augmented Generation (RAG)",
        "llm": "Large Language Model (LLM)",
        "nlp": "Natural Language Processing (NLP)",
    }

    q_clean = q.strip()
    if q_clean.lower() in abbr:
        q_search = abbr[q_clean.lower()]
    else:
        q_search = q_clean

    docs = db.similarity_search(q_search,k=20)
    print("\n--- Sources used (top chunks) ---")
    for i, d in enumerate(docs, 1):
        src = d.metadata.get("source", "unknown")
        page = d.metadata.get("page", "?")
        print(f"[{i}] {src} | page {page}")
    context = "\n\n---\n\n".join([d.page_content for d in docs])

    prompt = f"""
    You are an assistant for question answering over a set of documents.

    Use ONLY the information in the CONTEXT.
    If the answer is not in the CONTEXT, say exactly:
    "I could not find the answer in the provided documents."
    
    Texts:
    {context}

    Question:
    {q}

    INSTRUCTIONS:
    - Give a short, direct definition first (1-2 sentences).
    - Then add 2-3 bullet points with key details ONLY if they appear in the context.
    - Do NOT use outside knowledge.


    Answer:
    """
    answer = llm.invoke(prompt)
    print("\n Answer:")
    print(answer.content)
