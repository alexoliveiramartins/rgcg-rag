from fastapi import FastAPI
from pydantic import BaseModel

from src.llm import generate_response


class Pergunta(BaseModel):
    pergunta: str


app = FastAPI()


@app.post("/pergunta")
def perguntar(pergunta: Pergunta):
    if not pergunta.pergunta.strip():
        return {"response": "Empty or invalid query"}
    return {"response": generate_response(pergunta.pergunta)}


@app.get("/health")
def health():
    return {"ok": True}
