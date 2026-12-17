import uuid
from typing import Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from agent import service
from api.schemas_chat import ChatRequest, SourceOut
from api.security import get_current_user
from database.models import User
from database.session import get_db

router = APIRouter(prefix="/agent", tags=["agent"])


class AgentRequest(ChatRequest):
    allow_web: bool = True


class ResumeRequest(BaseModel):
    run_id: uuid.UUID
    answer: str | None = Field(None, max_length=500)
    approved: bool | None = None


class AgentResponse(BaseModel):
    status: Literal["completed", "needs_input"]
    run_id: str
    interrupt: dict | None = None
    conversation_id: uuid.UUID | None = None
    answer: str | None = None
    sources: list[SourceOut] = []
    route: str | None = None
    tools_used: list[str] = []


@router.post("/chat", response_model=AgentResponse)
def agent_chat(body: AgentRequest, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return service.start(db, user.id, body.question, body.conversation_id,
                         body.document_ids, body.mode, body.allow_web)


@router.post("/resume", response_model=AgentResponse)
def agent_resume(body: ResumeRequest, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return service.resume(db, user.id, str(body.run_id), body.answer, body.approved)