"""The web service. Run it with: uv run uvicorn support_agent.api:app"""

import json
import secrets
import sqlite3
import threading
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import BaseModel, Field

from support_agent import config, policies
from support_agent.graph import Agent
from support_agent.llm import model
from support_agent.privacy import redact
from support_agent.shop import Shop, customer_of

RUNS = config.ROOT / "runs"
PAGE = Path(__file__).with_name("page.html")


class Message(BaseModel):
    conversation: str = Field(pattern=r"^[\w-]{1,40}$")
    text: str = Field(min_length=1, max_length=1000)


class Verdict(BaseModel):
    approved: bool


class Reply(BaseModel):
    answer: str
    status: str
    sources: list[str] = []
    path: list[dict] = []


def create_app(agent: Agent | None = None, log: Path = RUNS / "trace.jsonl") -> FastAPI:
    """Tests pass their own agent. Without one, the real model and a file for the checkpoints."""
    lock = threading.Lock()  # one message at a time: the local model cannot do more anyway

    @asynccontextmanager
    async def life(app: FastAPI):
        if agent:
            app.state.agent = agent
            yield
            return
        RUNS.mkdir(exist_ok=True)
        db = sqlite3.connect(RUNS / "checkpoints.sqlite", check_same_thread=False)
        policies.store()
        app.state.agent = Agent(Shop(), model(), SqliteSaver(db))
        yield
        db.close()

    app = FastAPI(title="Customer Support Agent", lifespan=life)
    bearer = HTTPBearer()

    def customer(token: Annotated[HTTPAuthorizationCredentials, Depends(bearer)]) -> dict:
        found = customer_of(token.credentials)
        if not found:
            raise HTTPException(401, "unknown token")
        return found

    def staff(token: Annotated[HTTPAuthorizationCredentials, Depends(bearer)]) -> None:
        if not secrets.compare_digest(token.credentials.encode(), config.STAFF_TOKEN.encode()):
            raise HTTPException(403, "only for the support team")

    def record(thread: str, text: str, state: dict) -> Reply:
        line = {
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
            "thread": thread,
            "text": redact(text),
            "status": state["status"],
            "answer": redact(state["answer"]),
            "reason": state.get("reason", ""),
            "path": state.get("path", []),
        }
        log.parent.mkdir(exist_ok=True, parents=True)
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
        return Reply(**{k: state[k] for k in Reply.model_fields if k in state})

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def page() -> str:
        return PAGE.read_text(encoding="utf-8")

    @app.post("/chat")
    def chat(body: Message, who: Annotated[dict, Depends(customer)], request: Request) -> Reply:
        # The customer's ID is part of the thread, so nobody can open another person's conversation.
        thread = f"{who['id']}.{body.conversation}"
        with lock:
            state = request.app.state.agent.ask(thread, who["id"], body.text)
            return record(thread, body.text, state)

    @app.get("/chat/{conversation}")
    def last(conversation: str, who: Annotated[dict, Depends(customer)], request: Request) -> Reply:
        """The page asks here whether a colleague has decided."""
        agent = request.app.state.agent
        thread = f"{who['id']}.{conversation}"
        state = agent.state(thread)
        if not state:
            raise HTTPException(404, "no such conversation")
        if agent.waiting(thread):
            return Reply(answer="", status="approval")
        return Reply(**{k: state[k] for k in ("answer", "status", "sources") if k in state})

    @app.get("/approvals", dependencies=[Depends(staff)])
    def approvals(request: Request) -> list[dict]:
        agent = request.app.state.agent
        threads = {c.config["configurable"]["thread_id"] for c in agent.graph.checkpointer.list(None)}
        return [{"thread": t, **offer} for t in sorted(threads) if (offer := agent.waiting(t))]

    @app.post("/approvals/{thread}", dependencies=[Depends(staff)])
    def decide(thread: str, body: Verdict, request: Request) -> Reply:
        with lock:
            try:
                state = request.app.state.agent.decide(thread, body.approved)
            except LookupError as error:
                raise HTTPException(409, str(error)) from error
            return record(thread, f"staff: {'approved' if body.approved else 'declined'}", state)

    return app


app = create_app()
