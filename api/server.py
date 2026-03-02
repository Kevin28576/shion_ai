from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field

from aurora.serving.predictor import AuroraPredictor
from aurora.serving.reply import generate_supportive_reply

app = FastAPI(title="AURORA AI API")
predictor = AuroraPredictor()


class ChatRequest(BaseModel):
    message: str
    history: list[dict] = Field(default_factory=list)


class ChatResponse(BaseModel):
    reply: str
    sentiment: str
    intensity: float


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    out = predictor.predict_dialogue(req.message, req.history)
    reply = generate_supportive_reply(req.message, out["sentiment"], out["intensity"])
    return ChatResponse(reply=reply, sentiment=out["sentiment"], intensity=float(out["intensity"]))


@app.get("/health")
def health():
    return {"status": "ok"}
