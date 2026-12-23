"""End-to-end tests on tiny generated PDFs (your real documents are not touched).

Run:  python -m pytest -q
"""
import sys
import types
from pathlib import Path

import httpx
import pymupdf
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "rag"))
import answer
import api
import config
import ingest
import retrieve
from fastapi.testclient import TestClient


def make_pdf(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    doc.new_page().insert_textbox(pymupdf.Rect(50, 50, 545, 790), text, fontsize=14)
    doc.save(path)


def make_scan(path, text):
    """A page that is only an image, so it can be read only with OCR."""
    source = pymupdf.open()
    source.new_page().insert_text((50, 100), text, fontsize=18)
    scan = pymupdf.open()
    page = scan.new_page()
    page.insert_image(page.rect, pixmap=source[0].get_pixmap(dpi=200))
    scan.save(path)


@pytest.fixture(scope="module", autouse=True)
def index(tmp_path_factory):
    docs = tmp_path_factory.mktemp("docs")
    make_pdf(docs / "public" / "handbook.pdf", "Office hours are 9am to 5pm on weekdays.")
    make_pdf(docs / "hr" / "salary.pdf", "Salary bands: Grade B earns 70000 per year.")
    make_pdf(docs / "admin" / "keys.pdf", "Server room keys are kept by the security lead.")
    make_scan(docs / "public" / "scan.pdf", "The parking permit fee is 25 dollars.")
    patch = pytest.MonkeyPatch()
    patch.setattr(config, "QDRANT_PATH", tmp_path_factory.mktemp("db"))
    patch.setattr(sys, "argv", ["ingest", "--data-dir", str(docs)])
    patch.setattr(retrieve, "_client", None)
    patch.setattr(retrieve, "_bm25_cache", {})
    patch.delenv("ANTHROPIC_API_KEY", raising=False)
    patch.delenv("GROQ_API_KEY", raising=False)
    ingest.main()
    yield
    retrieve.get_client().close()
    patch.undo()


def test_chunks_overlap_and_cover_the_text():
    text = "".join(str(i % 10) for i in range(2000))
    chunks = list(ingest.chunk_text(text, 800, 150))
    assert chunks[0][-150:] == chunks[1][:150]
    assert chunks[-1].endswith(text[-50:])


@pytest.mark.parametrize("mode", ["dense", "hybrid"])
@pytest.mark.parametrize("role", ["public", "hr", "admin"])
def test_a_role_never_sees_forbidden_documents(role, mode):
    found = retrieve.search("salary bands and server room keys", role, k=10, mode=mode)
    assert found
    assert {c["role"] for c in found} <= set(config.ROLE_ACCESS[role])


def test_scanned_page_is_read_with_ocr():
    top = retrieve.search("parking permit fee", "public", k=1)[0]
    assert top["file"] == "scan.pdf"
    assert "25" in top["text"]


def test_unknown_role_is_refused():
    with pytest.raises(ValueError):
        retrieve.search("anything", "intruder")


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api, "USERS", {"pat": ("test-pass-1", "public")})
    monkeypatch.setattr(api, "_usage", {})
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    return TestClient(api.app)


def auth(client):
    reply = client.post("/login", json={"username": "pat", "password": "test-pass-1"})
    return {"Authorization": f"Bearer {reply.json()['token']}"}


def test_page_loads(client):
    assert client.get("/").status_code == 200


def test_bad_logins_are_refused(client, monkeypatch):
    monkeypatch.setattr(api.time, "sleep", lambda s: None)
    for body in ({"username": "pat", "password": "wrong"}, {"username": "x", "password": "y"}):
        assert client.post("/login", json=body).status_code == 401
    assert client.post("/ask", json={"question": "salary?"}).status_code in (401, 403)
    forged = {"Authorization": "Bearer not-a-real-token"}
    assert client.post("/ask", json={"question": "salary?"}, headers=forged).status_code == 401


def test_answers_cite_only_allowed_files(client):
    reply = client.post("/ask", json={"question": "What does Grade B earn?"}, headers=auth(client))
    files = {c["file"] for c in reply.json()["citations"]}
    assert files and files <= {"handbook.pdf", "scan.pdf"}


def test_question_limit(client, monkeypatch):
    monkeypatch.setattr(api, "MAX_QUESTIONS_PER_HOUR", 1)
    headers = auth(client)
    assert client.post("/ask", json={"question": "office hours"}, headers=headers).status_code == 200
    assert client.post("/ask", json={"question": "office hours"}, headers=headers).status_code == 429


def test_llm_receives_only_allowed_sources(monkeypatch):
    """The real Claude API is replaced by a fake: this checks what we would send."""
    sent = {}

    class Fake:
        def __init__(self):
            self.messages = self

        def create(self, **kwargs):
            sent.update(kwargs)
            return types.SimpleNamespace(
                content=[types.SimpleNamespace(type="text", text="Nine to five [1].")])

    monkeypatch.setitem(sys.modules, "anthropic", types.SimpleNamespace(Anthropic=Fake))
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-test-value")
    result = answer.answer("When are office hours?", "public")
    assert result["answer"] == "Nine to five [1]."
    assert "handbook.pdf" in sent["messages"][0]["content"]
    assert "salary.pdf" not in sent["messages"][0]["content"]


def test_groq_receives_only_allowed_sources(monkeypatch):
    sent = {}

    def fake_post(url, json, headers, timeout):
        sent.update(json)
        return httpx.Response(200, request=httpx.Request("POST", url),
                              json={"choices": [{"message": {"content": "Nine to five [1]."}}]})

    monkeypatch.setattr(answer.httpx, "post", fake_post)
    monkeypatch.setenv("GROQ_API_KEY", "fake-test-value")
    assert answer.answer("When are office hours?", "public")["answer"] == "Nine to five [1]."
    prompt = sent["messages"][1]["content"]
    assert "handbook.pdf" in prompt and "salary.pdf" not in prompt


def test_groq_limit_still_returns_sources(monkeypatch):
    def fake_post(url, **kwargs):
        return httpx.Response(429, request=httpx.Request("POST", url))

    monkeypatch.setattr(answer.httpx, "post", fake_post)
    monkeypatch.setenv("GROQ_API_KEY", "fake-test-value")
    result = answer.answer("When are office hours?", "public")
    assert "limit" in result["answer"] and result["citations"]


@pytest.mark.parametrize("reply, shows_sources", [
    ("I don't know based on the documents.", False),
    ("I don\u2019t know based on the documents.", False),
    ("Nine to five [1].", True),
])
def test_sources_are_hidden_when_there_is_no_answer(monkeypatch, reply, shows_sources):
    monkeypatch.setattr(answer, "ask_groq", lambda prompt: reply)
    monkeypatch.setenv("GROQ_API_KEY", "fake-test-value")
    result = answer.answer("When are office hours?", "public")
    assert result["answer"] == reply
    assert bool(result["citations"]) == shows_sources


def test_refusal_scoring_counts_both_kinds_of_mistake():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))
    import refusal_eval
    replies = {"a": "I don't know based on the documents.", "b": "Made up [1].",
               "c": "Right [1].", "d": "I don't know based on the documents."}
    cases = [{"question": q, "role": "public", "should_refuse": q in "ab"} for q in "abcd"]
    report = refusal_eval.score(cases, lambda q, role: {"answer": replies[q]})
    assert report["refused_when_it_should"] == {"correct": 1, "total": 2}
    assert report["answered_when_it_should"] == {"correct": 1, "total": 2}


def test_refusal_scoring_stops_on_an_outage():
    import refusal_eval
    cases = [{"question": "a", "role": "public", "should_refuse": True}]
    broken = {"answer": "The answer service is not available right now."}
    with pytest.raises(RuntimeError):
        refusal_eval.score(cases, lambda q, role: broken)


def test_faithfulness_wiring_with_a_fake_judge():
    """Half of the judged claims are supported, so the score must be 0.5."""
    import asyncio
    import json
    import faithfulness_eval
    from langchain_core.language_models import FakeListChatModel
    judge = FakeListChatModel(responses=[
        json.dumps({"statements": ["A is true.", "B is true."]}),
        json.dumps({"statements": [
            {"statement": "A is true.", "reason": "stated", "verdict": 1},
            {"statement": "B is true.", "reason": "absent", "verdict": 0}]})])

    def ask(question, role):
        if question == "unknown":
            return {"answer": "I don't know based on the documents.", "citations": []}
        return {"answer": "A and B are true [1].", "citations": [{"snippet": "A is true."}]}

    report = asyncio.run(faithfulness_eval.evaluate(["known", "unknown"], ask, judge))
    assert report["faithfulness"] == 0.5
    assert report["answers_scored"] == 1 and report["refused"] == ["unknown"]
