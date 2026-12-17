import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=2000)
    conversation_id: uuid.UUID | None = None      # omit to start a new conversation
    document_ids: list[uuid.UUID] | None = None   # omit to search all of the user's documents
    mode: Literal["vector", "keyword", "hybrid"] = "hybrid"


class SourceOut(BaseModel):
    id: int
    source: str
    file_type: str
    page: int | None = None
    paragraph: int | None = None
    title: str | None = None
    text: str


class ChatResponse(BaseModel):
    conversation_id: uuid.UUID
    answer: str
    latency_ms: int | None = None
    trace_url: str | None = None
    sources: list[SourceOut]


class ConversationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    title: str
    updated_at: datetime


class MessageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    role: str
    content: str
    created_at: datetime


class ConversationDetail(BaseModel):
    id: uuid.UUID
    title: str
    messages: list[MessageOut]


class SaveExchangeRequest(BaseModel):
    """Used by clients that do their own answering and only want the chat saved."""
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=2000)
    answer: str = Field(min_length=1, max_length=20000)
    conversation_id: uuid.UUID | None = None


class SaveExchangeResponse(BaseModel):
    conversation_id: uuid.UUID