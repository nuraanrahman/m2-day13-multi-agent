"""
main.py — FastAPI entrypoint for the multi-agent RAG system.

Endpoint:
  POST /multi-agent/ask
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from graph import graph


app = FastAPI(title="Multi-Agent RAG API")


class AskRequest(BaseModel):
    question: str


class AskResponse(BaseModel):
    final_answer: str
    agents_used: list[str]
    tech_answer: str
    domain_answer: str


@app.post("/multi-agent/ask", response_model=AskResponse)
async def multi_agent_ask(req: AskRequest):
    initial_state = {
        "question": req.question,
        "agents_to_call": [],
        "tech_answer": "",
        "domain_answer": "",
        "final_answer": "",
        "agents_used": [],
    }

    try:
        final = await graph.ainvoke(initial_state)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return AskResponse(
        final_answer=final.get("final_answer", ""),
        agents_used=final.get("agents_used", []),
        tech_answer=final.get("tech_answer", ""),
        domain_answer=final.get("domain_answer", ""),
    )


@app.get("/health")
async def health():
    return {"status": "ok"}
