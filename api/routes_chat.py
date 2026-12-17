import uuid
import time

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from api.chat_service import (
    answer_question,
    get_messages,
    get_user_conversation,
    save_exchange_for_user,
)
from api.schemas_chat import (
    ChatRequest,
    ChatResponse,
    ConversationDetail,
    ConversationOut,
    MessageOut,
    SaveExchangeRequest,
    SaveExchangeResponse,
)
from api.security import get_current_user
from database.models import Conversation, User
from database.session import get_db

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
def chat(body: ChatRequest, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    start = time.perf_counter()
    conversation_id, answer, sources, trace_url = answer_question(
        db, user.id, body.question, body.conversation_id, body.document_ids, body.mode
    )
    return ChatResponse(
        conversation_id=conversation_id,
        answer=answer,
        sources=sources,
        latency_ms=int((time.perf_counter() - start) * 1000),
        trace_url=trace_url,
    )

@router.post("/conversations/exchange", response_model=SaveExchangeResponse)
def save_exchange_route(
    body: SaveExchangeRequest,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Save a question and answer for the logged-in user (creates the conversation if needed)."""
    conversation_id = save_exchange_for_user(
        db, user.id, body.question, body.answer, body.conversation_id
    )
    return SaveExchangeResponse(conversation_id=conversation_id)


@router.get("/conversations", response_model=list[ConversationOut])
def list_conversations(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Only the logged-in user's chat history, newest first."""
    return (
        db.query(Conversation)
        .filter(Conversation.user_id == user.id)
        .order_by(Conversation.updated_at.desc())
        .all()
    )


@router.get("/conversations/{conversation_id}", response_model=ConversationDetail)
def read_conversation(
    conversation_id: uuid.UUID,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    conversation = get_user_conversation(db, user.id, conversation_id)
    messages = [MessageOut.model_validate(m) for m in get_messages(db, conversation.id)]
    return ConversationDetail(id=conversation.id, title=conversation.title, messages=messages)


@router.delete("/conversations/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)

def delete_conversation(
    conversation_id: uuid.UUID,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    conversation = get_user_conversation(db, user.id, conversation_id)
    db.delete(conversation)
    db.commit()