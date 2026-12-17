import json, os
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_community.retrievers import BM25Retriever
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent

load_dotenv()

emb = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vs = Chroma(persist_directory="chroma_db", embedding_function=emb)
_chunks = json.load(open("docs.json", encoding="utf-8"))
bm25 = BM25Retriever.from_documents(
    [Document(page_content=c["text"], metadata={"file": c["file"], "cell": c["cell"]}) for c in _chunks],
    k=4,
)

def fmt(ds):
    return "\n\n---\n\n".join(
        f"[{d.metadata['file']} cell {d.metadata['cell']}]\n{d.page_content}" for d in ds)

@tool
def semantic_search(query: str) -> str:
    """Meaning-based search over the project notebooks. Use for conceptual questions."""
    return fmt(vs.similarity_search(query, k=4))

@tool
def keyword_search(query: str) -> str:
    """BM25 exact-term search. Use for function names, variables, or specific numbers."""
    return fmt(bm25.invoke(query))

SYSTEM = """You are a teaching assistant for a university project containing Python notebooks:
Task 1, Task 2 (digital logic), Task 3 (Affine cipher), Task 4 (binary GCD, Euclidean GCD,
optimized GCD), and Features 1-4 (including NAND-only conversion and extended Euclid).
Always call a search tool before answering questions about the code. Answer only from the
retrieved context, cite the file name and cell, and if the context doesn't contain the answer,
say so. If a chunk is marked as an earlier draft, prefer the version marked final.
Keep answers concise and show code when useful Keep answers under 150 words unless the user asks for more detail.."""

llm = ChatOpenAI(
    model=os.getenv("OPENROUTER_MODEL", "openrouter/free"),
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
    temperature=0.2,
)
agent = create_agent(llm, [semantic_search, keyword_search], system_prompt=SYSTEM)

def _plain_rag(q):
    """Fallback for free models that handle tool calling badly."""
    ctx = fmt(vs.similarity_search(q, k=4)) + "\n\n---\n\n" + fmt(bm25.invoke(q))
    return llm.invoke([("system", SYSTEM), ("user", f"Context:\n{ctx}\n\nQuestion: {q}")]).content

def ask(question: str) -> str:
    try:
        r = agent.invoke({"messages": [("user", question)]})
        text = r["messages"][-1].content
        if isinstance(text, str) and text.strip():
            return text
    except Exception as e:
        print("agent failed, using plain RAG:", e)
    return _plain_rag(question)
