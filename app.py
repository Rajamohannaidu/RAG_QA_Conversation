## RAG Q&A Conversation With PDF Including Chat History
import streamlit as st
import os
import tempfile
from dotenv import load_dotenv

# ── All imports confirmed available in LangChain v1 ──────────────────────────
from langchain_community.vectorstores import FAISS
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.chat_message_histories import ChatMessageHistory

load_dotenv()
os.environ['HF_TOKEN'] = os.getenv("HF_TOKEN")

# ── Embeddings (loaded once) ──────────────────────────────────────────────────
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# ── Streamlit UI ──────────────────────────────────────────────────────────────
st.title("Conversational RAG — PDF Uploads + Chat History")
st.write("Upload PDFs and chat with their content")

api_key = st.text_input("Enter your Groq API key:", type="password")

if not api_key:
    st.warning("Please enter your Groq API key to continue.")
    st.stop()

llm = ChatGroq(groq_api_key=api_key, model_name="llama-3.1-8b-instant")

session_id = st.text_input("Session ID", value="default_session")

if "store" not in st.session_state:
    st.session_state.store = {}

# ── PDF Upload ────────────────────────────────────────────────────────────────
uploaded_files = st.file_uploader(
    "Choose PDF file(s)", type="pdf", accept_multiple_files=True
)

if not uploaded_files:
    st.info("Please upload at least one PDF to begin.")
    st.stop()

# ── Load & chunk documents ────────────────────────────────────────────────────
documents = []
for uploaded_file in uploaded_files:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name
    loader = PyPDFLoader(tmp_path)
    documents.extend(loader.load())
    os.unlink(tmp_path)

splitter = RecursiveCharacterTextSplitter(chunk_size=5000, chunk_overlap=500)
splits = splitter.split_documents(documents)
vectorstore = FAISS.from_documents(documents=splits, embedding=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

# ── Session history helper ────────────────────────────────────────────────────
def get_session_history(session: str) -> BaseChatMessageHistory:
    if session not in st.session_state.store:
        st.session_state.store[session] = ChatMessageHistory()
    return st.session_state.store[session]

# ── LCEL RAG chain with history (no legacy chain helpers needed) ──────────────
#
# Step 1: Contextualize the question using chat history
contextualize_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Given the chat history and the latest user question, "
     "reformulate the question to be standalone and self-contained. "
     "Do NOT answer it — only reformulate if needed, otherwise return as is."
    ),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

contextualize_chain = contextualize_prompt | llm | StrOutputParser()

def contextualize_question(data: dict) -> str:
    """If there's chat history, reformulate the question; otherwise use as-is."""
    if data.get("chat_history"):
        return contextualize_chain.invoke(data)
    return data["input"]

# Step 2: Retrieve docs based on the contextualized question
def retrieve_docs(data: dict) -> dict:
    question = contextualize_question(data)
    docs = retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in docs)
    return {
        "context": context,
        "input": data["input"],
        "chat_history": data.get("chat_history", []),
        "source_docs": docs,
    }

# Step 3: Answer using retrieved context + history
qa_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are an assistant for question-answering tasks. "
     "Use the retrieved context below to answer the question. "
     "If you don't know the answer, say so. "
     "Keep your answer to three sentences maximum.\n\n"
     "Context: {context}"
    ),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

answer_chain = qa_prompt | llm | StrOutputParser()

def full_rag_chain(data: dict) -> dict:
    enriched = retrieve_docs(data)
    answer = answer_chain.invoke({
        "context": enriched["context"],
        "input": enriched["input"],
        "chat_history": enriched["chat_history"],
    })
    return {"answer": answer, "source_docs": enriched["source_docs"]}

# Wrap with message history
rag_with_history = RunnableWithMessageHistory(
    RunnableLambda(full_rag_chain),
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history",
    output_messages_key="answer",
)

# ── Chat UI ───────────────────────────────────────────────────────────────────
user_input = st.text_input("Your question:")

if user_input:
    response = rag_with_history.invoke(
        {"input": user_input},
        config={"configurable": {"session_id": session_id}},
    )

    st.markdown("### Answer")
    st.write(response["answer"])

    with st.expander("💬 Chat History"):
        for msg in get_session_history(session_id).messages:
            role = "🧑 You" if isinstance(msg, HumanMessage) else "🤖 Assistant"
            st.markdown(f"**{role}:** {msg.content}")

    with st.expander("🔍 Source Documents"):
        for i, doc in enumerate(response["source_docs"], 1):
            source = doc.metadata.get("source", "unknown")
            st.markdown(f"**Chunk {i}** — `{source}`")
            st.write(doc.page_content)
            st.divider()