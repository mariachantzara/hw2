from fastapi import FastAPI
from src.api import router


app = FastAPI(
    title="HW2 Conversational AI Agent",
    description="RAG + HW1 prediction model agent for e-commerce purchase intention.",
    version="1.0"
)

app.include_router(router)