"""
test_multi.py — smoke-test the multi-agent RAG endpoint.

Run from the project root:
  python scripts/test_multi.py
"""
import asyncio
import httpx

BASE_URL = "http://localhost:8000"

QUESTIONS = [
    {
        "q": "How do I implement async pagination in FastAPI?",
        "expect": ["tech_agent"],
    },
    {
        "q": "Best conditioning drills for Muay Thai fighters?",
        "expect": ["domain_agent"],
    },
    {
        "q": "How can I build an async app to track my Muay Thai training?",
        "expect": ["tech_agent", "domain_agent"],
    },
]


async def run():
    async with httpx.AsyncClient(timeout=60.0) as client:
        for item in QUESTIONS:
            print(f"\n{'='*60}")
            print(f"Q: {item['q']}")
            print(f"Expected agents: {item['expect']}")

            resp = await client.post(
                f"{BASE_URL}/multi-agent/ask",
                json={"question": item["q"]},
            )
            resp.raise_for_status()
            data = resp.json()

            print(f"Agents fired:    {data['agents_used']}")
            routing_ok = sorted(data["agents_used"]) == sorted(item["expect"])
            print(f"Routing correct: {'YES' if routing_ok else 'NO — check supervisor prompt'}")
            print(f"\nFinal answer:\n{data['final_answer'][:300]}...")

            if data["tech_answer"]:
                print(f"\n[tech_agent excerpt]:\n{data['tech_answer'][:200]}...")
            if data["domain_answer"]:
                print(f"\n[domain_agent excerpt]:\n{data['domain_answer'][:200]}...")


if __name__ == "__main__":
    asyncio.run(run())
