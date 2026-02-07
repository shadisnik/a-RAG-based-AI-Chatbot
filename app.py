import os
import time
import streamlit as st
from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_community.embeddings import GPT4AllEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import ChatGoogleGenerativeAIError

# -----------------------
# Config / Setup
# -----------------------
load_dotenv()

CHROMA_PATH = "chroma_new"  

embeddings = GPT4AllEmbeddings(
    model_name="all-MiniLM-L6-v2.gguf2.f16.gguf",
    gpt4all_kwargs={"allow_download": "True"},
)

db = Chroma(
    persist_directory=CHROMA_PATH,
    embedding_function=embeddings,
)

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
)

st.set_page_config(page_title="RAG Chatbot", page_icon="🤖")

# -----------------------
# UI
# -----------------------
st.title("🤖 RAG Chatbot")
st.write("Ask questions based on your PDF documents (RAG with Chroma + Gemini)")

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

question = st.chat_input("Type your question and press Enter...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            docs = db.similarity_search(question, k=12)

            context = "\n\n---\n\n".join([d.page_content for d in docs])

            prompt = f"""
You are an assistant for question answering over a set of documents.

Use ONLY the information in the CONTEXT.
If the answer is not in the CONTEXT, say exactly:
"I could not find the answer in the provided documents."

CONTEXT:
{context}

QUESTION:
{question}

INSTRUCTIONS:
- Give a short, direct definition first (1-2 sentences).
- Then add 2-3 bullet points with key details ONLY if they appear in the context.
- Do NOT use outside knowledge.

ANSWER:
"""

            try:
                answer = llm.invoke(prompt)
                answer_text = answer.content

                st.markdown(answer_text)
                st.session_state.messages.append({"role": "assistant", "content": answer_text})

                with st.expander("Sources (PDF + page)"):
                    for i, d in enumerate(docs, 1):
                        src = d.metadata.get("source", "unknown")
                        page = d.metadata.get("page", "?")
                        st.write(f"[{i}] {src} | page {page}")

            except ChatGoogleGenerativeAIError as e:
                msg = str(e)
                # Rate limit
                if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                    st.warning("wait and try again")
                    st.info("wait")
                else:
                    st.error(msg)
