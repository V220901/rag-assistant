"""FastAPI app: login, role-based Q&A with citations, and the web page.

Run:  uvicorn api:app --app-dir src/rag
Users come from the APP_USERS setting: name:password:role,name:password:role
"""
import hmac
import os
import secrets
import sys
import threading
import time
from pathlib import Path

import jwt
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config
from answer import answer

load_dotenv(config.ROOT / ".env")

# If no secret is set, make a random one (logins then expire on restart).
SECRET = os.getenv("JWT_SECRET") or secrets.token_hex(32)
USERS = {}
for entry in filter(None, os.getenv("APP_USERS", "").split(",")):
    name, password, role = entry.strip().split(":")
    USERS[name] = (password, role)

MAX_QUESTIONS_PER_HOUR = 30  # per user: protects your LLM bill on a public link
_usage = {}
_lock = threading.Lock()     # the local vector DB is not thread-safe

app = FastAPI(title="RAG Assistant")
bearer = HTTPBearer()


class Login(BaseModel):
    username: str
    password: str


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


@app.get("/")
def home():
    return FileResponse(config.ROOT / "static" / "index.html")


@app.post("/login")
def login(body: Login):
    password, role = USERS.get(body.username, (None, None))
    if password is None or not hmac.compare_digest(password.encode(), body.password.encode()):
        time.sleep(1)  # slows down password guessing
        raise HTTPException(401, "Wrong username or password")
    token = jwt.encode({"sub": body.username, "role": role,
                        "exp": int(time.time()) + 8 * 3600}, SECRET, algorithm="HS256")
    return {"token": token, "role": role}


def current_user(creds: HTTPAuthorizationCredentials = Depends(bearer)):
    try:
        return jwt.decode(creds.credentials, SECRET, algorithms=["HS256"])
    except jwt.PyJWTError:
        raise HTTPException(401, "Please log in again")


@app.post("/ask")
def ask(body: Question, user=Depends(current_user)):
    # The role comes from the signed token, never from what the browser sends.
    now = time.time()
    with _lock:
        recent = [t for t in _usage.get(user["sub"], []) if now - t < 3600]
        if len(recent) >= MAX_QUESTIONS_PER_HOUR:
            raise HTTPException(429, "Hourly question limit reached")
        _usage[user["sub"]] = recent + [now]
        return answer(body.question, user["role"])
