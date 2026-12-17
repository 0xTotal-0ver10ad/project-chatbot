from pathlib import Path
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from bot import ask, reset

load_dotenv()
STATIC = Path(__file__).parent / "static"

def client_ip(request: Request):
    return request.headers.get("x-forwarded-for", request.client.host).split(",")[0].strip()

limiter = Limiter(key_func=client_ip)
app = FastAPI()
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

class Q(BaseModel):
    question: str
    session_id: str = "default"   # one id per browser conversation -> chat memory

class R(BaseModel):
    session_id: str

@app.post("/chat")
@limiter.limit("10/minute")
def chat(request: Request, q: Q):
    try:
        return ask(q.question[:1000], q.session_id[:64])   # {"answer": ..., "references": [...]}
    except Exception as e:
        print("error:", e)
        return {"answer": "Sorry, the AI model is busy or rate-limited right now. Please try again in a minute.",
                "references": []}

@app.post("/reset")
def reset_chat(r: R):
    reset(r.session_id[:64])
    return {"status": "ok"}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/")
def home():
    return FileResponse(STATIC / "index.html")
