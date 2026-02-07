from langchain_chroma import Chroma
from langchain_community.embeddings import GPT4AllEmbeddings

CHROMA_PATH = "chroma"

embeddings = GPT4AllEmbeddings(
    model_name="all-MiniLM-L6-v2.gguf2.f16.gguf",
    gpt4all_kwargs={"allow_download": "True"},
)

db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)

while True:
    q = input("\nenter a question (or exit): ").strip()
    if q.lower() == "exit":
        break

    docs = db.similarity_search(q, k=3)

    print("\nrelated chunks")
    for i, d in enumerate(docs, 1):
        print(f"\n[{i}]")
        print(d.page_content[:700])

