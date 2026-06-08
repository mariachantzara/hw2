from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import time

#from agent import chat_with_agent
from src.agent import chat_with_agent


router = APIRouter()


class ChatRequest(BaseModel):
    message: str
    session_id: str


class ChatResponse(BaseModel):
    response: str


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    response = chat_with_agent(
        message=request.message,
        session_id=request.session_id
    )

    return ChatResponse(response=response)


def fake_stream(text):
    words = text.split()

    for word in words:
        yield f"data: {word}\n\n"
        time.sleep(0.05)


@router.post("/chat/stream")
def chat_stream(request: ChatRequest):

    response = chat_with_agent(
        message=request.message,
        session_id=request.session_id
    )

    return StreamingResponse(
        fake_stream(response),
        media_type="text/event-stream"
    )