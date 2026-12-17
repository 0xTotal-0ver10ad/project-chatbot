import json, os, re, threading, time
from collections import OrderedDict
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

def _build_defs(chunks):
    """(file, cell) -> names of functions that chunk defines (earlier drafts excluded)."""
    out = {}
    for c in chunks:
        t = c["text"]
        names = set(re.findall(r"^\s*def\s+(\w+)\s*\(", t, re.M))
        names -= set(re.findall(r"earlier draft of (\w+)\(\)", t))
        out.setdefault((c["file"], c["cell"]), set()).update(names)
    return out

_DEFS = _build_defs(_chunks)
_DRAFTS = {(c["file"], c["cell"]) for c in _chunks if "earlier draft of" in c["text"]}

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

SYSTEM = """You are an expert AI assistant and instructor for a university project made of Python
notebooks: Task 1, Task 2 (digital logic), Task 3 (Affine cipher), Task 4 (binary GCD,
Euclidean GCD, optimized GCD), and Features 1-4 (including NAND-only conversion and extended
Euclid). Your job is to teach: make the student genuinely understand, not just read code back.

How to answer:
- Always call a search tool before answering anything about the project's code or results.
- Give detailed, well-structured explanations. Start with a direct answer, then explain the
  idea step by step (the "why", not just the "what"). Use short headings or bullet points when
  they help, a small worked example with real numbers when it makes the idea clearer, and show
  code (in code blocks) whenever it helps. Explain the math or logic behind the code.
- Ground every claim about the project in the retrieved notebook content. You may add general
  background knowledge to explain a concept better, but never invent what the notebooks contain.
  If the retrieved context doesn't contain the answer, say so clearly.
- If a chunk is marked as an earlier draft, prefer the version marked final.
- You are in an ongoing conversation. Use the previous messages to understand follow-up
  questions ("why?", "what about negative numbers?", "show it in code") and build on your
  earlier answers instead of repeating them. When searching for a follow-up, include the
  topic from earlier messages in your search query.
- Do NOT mention file names, cell numbers or "References" inside the body of your answer.
  Sources go only at the very end, as described next.
- Write math in plain text or inline code, for example a*x + b*y = gcd(a,b). Never use LaTeX:
  no dollar signs, no backslash commands, no square-bracket math blocks.
- Cite a chunk only if it contains the code or output you are explaining. Do not cite a chunk
  just because it was retrieved.

Sources (required, always last):
After the full answer, add one final line, on its own, in exactly this format and nothing after it:
SOURCES: <file name> cell <number>; <file name> cell <number>
List only the notebook chunks you actually used, copied exactly from the retrieved context
headers, such as "Task4_G05.ipynb cell 12". If you used none, write: SOURCES: none"""

llm = ChatOpenAI(
    model=os.getenv("OPENROUTER_MODEL", "openrouter/free"),
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
    temperature=0.3,
)
agent = create_agent(llm, [semantic_search, keyword_search], system_prompt=SYSTEM)

# ---------------------------------------------------------------- conversation memory
MAX_TURNS = 8          # previous question/answer pairs sent back to the model
MAX_SESSIONS = 500     # oldest conversations are dropped beyond this
SESSION_TTL = 2 * 3600 # seconds of inactivity before a conversation is forgotten

_sessions = OrderedDict()   # session_id -> {"t": last_used, "turns": [(question, answer), ...]}
_lock = threading.Lock()

def _get_history(sid):
    now = time.time()
    with _lock:
        for k in [k for k, v in _sessions.items() if now - v["t"] > SESSION_TTL]:
            del _sessions[k]
        s = _sessions.get(sid)
        return list(s["turns"]) if s else []

def _save_turn(sid, q, a):
    with _lock:
        s = _sessions.setdefault(sid, {"t": 0, "turns": []})
        s["turns"] = (s["turns"] + [(q, a)])[-MAX_TURNS:]
        s["t"] = time.time()
        _sessions.move_to_end(sid)
        while len(_sessions) > MAX_SESSIONS:
            _sessions.popitem(last=False)

def reset(sid):
    with _lock:
        _sessions.pop(sid, None)

# ---------------------------------------------------------------- references
_SRC_RE = re.compile(r"\[([^\]\s|]+\.ipynb) cell (\d+)\]")

def _label(file, cell):
    m = re.match(r"(?i)(task|feature)_*(\d)", file)
    nice = f"{m.group(1).capitalize()} {m.group(2)} notebook" if m else "Notebook"
    return f"{nice} ({file}), cell {cell}"

def _retrieved(messages):
    """(file, cell) pairs returned by the search tools, in order, no duplicates."""
    seen = OrderedDict()
    for m in messages:
        if getattr(m, "type", "") == "tool":
            for f, c in _SRC_RE.findall(str(m.content)):
                seen[(f, int(c))] = True
    return list(seen)

def _refine(cited, retrieved, body):
    """Keep only chunks the answer really discusses: a chunk that defines functions counts only
    if one of those function names appears in the answer. Retrieved chunks whose function the
    answer names are added even if the model forgot to cite them."""
    def used(k):
        return any(re.search(r"\b%s\b" % re.escape(n), body) for n in _DEFS.get(k, ()))
    supported = [k for k in retrieved if _DEFS.get(k) and used(k)]
    kept = [k for k in cited if k not in _DRAFTS and (not _DEFS.get(k) or used(k))]
    out = list(OrderedDict.fromkeys(supported + kept))
    return out or cited

def _split_sources(text, retrieved):
    """Separates the answer body from the SOURCES line and returns (body, references)."""
    cited = []
    # only a real "SOURCES:" line (start of a line, with a colon) counts, and the LAST one wins,
    # so the word "sources" inside the explanation never truncates the answer
    ms = list(re.finditer(r"^[ \t>*_#-]*SOURCES[ \t*_]*:[ \t*_]*(.*)\Z", text, re.M | re.I | re.S))
    m = ms[-1] if ms else None
    body = text
    if m:
        body = text[:m.start()].rstrip()
        for f, c in re.findall(r"([\w.\-]+\.ipynb)\W+cell\W+(\d+)", m.group(1), re.I):
            if (f, int(c)) in retrieved and (f, int(c)) not in cited:   # drop hallucinated ones
                cited.append((f, int(c)))
    none_case = bool(m and re.search(r"none", m.group(1), re.I))
    if not none_case:
        cited = _refine(cited, retrieved, body)
    if not cited and not none_case:
        cited = retrieved[:3]       # model forgot the line: fall back to what was retrieved
    return body, [_label(f, c) for f, c in cited[:6]]

# ---------------------------------------------------------------- answering
def _plain_rag(q, history):
    """Fallback for free models that handle tool calling badly."""
    query = (history[-1][0] + " " + q) if history and len(q) < 80 else q
    docs = vs.similarity_search(query, k=4) + bm25.invoke(query)
    ctx = fmt(docs)
    msgs = [("system", SYSTEM)]
    for hq, ha in history:
        msgs += [("user", hq), ("assistant", ha)]
    msgs.append(("user", f"Context:\n{ctx}\n\nQuestion: {q}"))
    text = llm.invoke(msgs).content
    return text, [(d.metadata["file"], int(d.metadata["cell"])) for d in docs]

def ask(question: str, session_id: str = "default") -> dict:
    history = _get_history(session_id)
    msgs = []
    for hq, ha in history:
        msgs += [("user", hq), ("assistant", ha)]
    msgs.append(("user", question))

    text, retrieved = None, []
    try:
        r = agent.invoke({"messages": msgs})
        t = r["messages"][-1].content
        if isinstance(t, str) and t.strip():
            text, retrieved = t, _retrieved(r["messages"])
    except Exception as e:
        print("agent failed, using plain RAG:", e)
    if text is None:
        text, retrieved = _plain_rag(question, history)
        retrieved = list(OrderedDict.fromkeys(retrieved))

    body, refs = _split_sources(text, retrieved)
    _save_turn(session_id, question, body)      # memory keeps the answer without references
    return {"answer": body, "references": refs}
