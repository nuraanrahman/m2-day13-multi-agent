"""
nodes.py — the four graph nodes for the multi-agent RAG system.

supervisor    — routes the question to the right specialist(s)
tech_agent    — retrieves from FastAPI/Python/async/RAG sections
domain_agent  — retrieves from Muay Thai/training/conditioning sections
synthesizer   — merges specialist answers into a unified response
"""
import json

from openai import AsyncOpenAI
from sqlalchemy import text

import config
from db import AsyncSessionLocal
from state import MultiAgentState

_client = AsyncOpenAI(api_key=config.OPENAI_API_KEY)


# ── Shared helpers ────────────────────────────────────────────────────────────

async def _embed(query: str) -> list[float]:
    resp = await _client.embeddings.create(
        model="text-embedding-3-small",
        input=[query],
    )
    return resp.data[0].embedding


async def _vector_search_filtered(
    query: str,
    where_clause: str,
    top_k: int = 5,
) -> list[dict]:
    """Run a pgvector cosine search restricted to a section_header pattern."""
    vec = await _embed(query)
    vec_str = "[" + ",".join(str(x) for x in vec) + "]"

    sql = text(f"""
        SELECT text, section_header, source_file
        FROM chunks
        WHERE owner_id = :owner_id
          AND ({where_clause})
        ORDER BY embedding <=> CAST(:vec AS vector)
        LIMIT :top_k
    """)

    async with AsyncSessionLocal() as db:
        result = await db.execute(sql, {
            "owner_id": config.DEFAULT_OWNER_ID,
            "vec": vec_str,
            "top_k": top_k,
        })
        rows = result.fetchall()

    return [
        {"text": r.text, "section_header": r.section_header, "source_file": r.source_file}
        for r in rows
    ]


# ── supervisor ────────────────────────────────────────────────────────────────

async def supervisor_node(state: MultiAgentState) -> dict:
    """Decide which specialists to call using gpt-4o-mini."""
    resp = await _client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a routing supervisor. Given a user question, decide which specialist(s) "
                    "should handle it.\n\n"
                    "Available specialists:\n"
                    "  - tech_agent: handles questions about FastAPI, Python, async programming, RAG systems\n"
                    "  - domain_agent: handles questions about Muay Thai, combat sports training, conditioning\n\n"
                    "Output ONLY a JSON array of specialist names to call. "
                    "Examples: [\"tech_agent\"] or [\"domain_agent\"] or [\"tech_agent\", \"domain_agent\"]"
                ),
            },
            {"role": "user", "content": state["question"]},
        ],
    )
    raw = resp.choices[0].message.content.strip()
    try:
        agents = json.loads(raw)
        # Sanitise: keep only valid names
        valid = {"tech_agent", "domain_agent"}
        agents = [a for a in agents if a in valid]
        if not agents:
            agents = ["tech_agent", "domain_agent"]
    except (json.JSONDecodeError, TypeError):
        agents = ["tech_agent", "domain_agent"]

    return {"agents_to_call": agents}


# ── tech_agent ────────────────────────────────────────────────────────────────

_TECH_FILTER = (
    "section_header ILIKE '%FastAPI%' OR "
    "section_header ILIKE '%Python%' OR "
    "section_header ILIKE '%async%' OR "
    "section_header ILIKE '%RAG%'"
)


async def tech_agent(state: MultiAgentState) -> dict:
    """Specialist for FastAPI / Python / async / RAG questions."""
    question = state["question"]
    chunks = await _vector_search_filtered(question, _TECH_FILTER)

    context = "\n\n".join(
        f"[{i+1}] (section: {c['section_header']}) {c['text']}"
        for i, c in enumerate(chunks)
    ) or "No relevant technical documentation found."

    resp = await _client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a technical expert in FastAPI, Python, async programming, and RAG systems. "
                    "Answer the question using ONLY the provided passages. "
                    "Cite sources by their bracketed number [N]."
                ),
            },
            {
                "role": "user",
                "content": f"Passages:\n{context}\n\nQuestion: {question}",
            },
        ],
    )
    return {
        "tech_answer": resp.choices[0].message.content.strip(),
        "agents_used": ["tech_agent"],
    }


# ── domain_agent ──────────────────────────────────────────────────────────────

_DOMAIN_FILTER = (
    "section_header ILIKE '%Muay Thai%' OR "
    "section_header ILIKE '%training%' OR "
    "section_header ILIKE '%conditioning%'"
)


async def domain_agent(state: MultiAgentState) -> dict:
    """Specialist for Muay Thai / combat sports training / conditioning questions."""
    question = state["question"]
    chunks = await _vector_search_filtered(question, _DOMAIN_FILTER)

    context = "\n\n".join(
        f"[{i+1}] (section: {c['section_header']}) {c['text']}"
        for i, c in enumerate(chunks)
    ) or "No relevant training documentation found."

    resp = await _client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a Muay Thai and combat sports conditioning expert. "
                    "Answer the question using ONLY the provided passages. "
                    "Cite sources by their bracketed number [N]."
                ),
            },
            {
                "role": "user",
                "content": f"Passages:\n{context}\n\nQuestion: {question}",
            },
        ],
    )
    return {
        "domain_answer": (resp.choices[0].message.content or "").strip(),
        "agents_used": ["domain_agent"],
    }


# ── synthesizer ───────────────────────────────────────────────────────────────

async def synthesizer_node(state: MultiAgentState) -> dict:
    """Merge specialist answers into a single coherent response."""
    tech = state.get("tech_answer", "")
    domain = state.get("domain_answer", "")

    # If only one specialist ran, return their answer directly
    if tech and not domain:
        return {"final_answer": tech}
    if domain and not tech:
        return {"final_answer": domain}

    # Both ran — synthesize into a unified response
    resp = await _client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a synthesis expert. Two specialist agents have answered different aspects "
                    "of a user's question. Combine their answers into a single, coherent response. "
                    "Preserve citations from both answers. Label sections clearly if they cover "
                    "different domains."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Original question: {state['question']}\n\n"
                    f"Technical answer:\n{tech}\n\n"
                    f"Domain/training answer:\n{domain}"
                ),
            },
        ],
    )
    return {"final_answer": (resp.choices[0].message.content or "").strip()}
