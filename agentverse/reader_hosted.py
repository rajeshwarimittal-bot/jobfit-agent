"""JobFit Posting Reader - Agentverse hosted agent.
Turns a job link or pasted posting into structured requirements.
Needs secret: ASI_ONE_API_KEY"""

import json
import os
import re
from typing import List, Optional

import requests
from openai import OpenAI
from uagents import Agent, Context, Model


class ReadRequest(Model):
    session_id: str
    job_url: Optional[str] = None
    job_text: Optional[str] = None


class ReadResponse(Model):
    session_id: str
    role: str = ""
    company: str = ""
    must_have: List[str] = []
    nice_to_have: List[str] = []
    summary: str = ""
    error: Optional[str] = None


def llm_json(system: str, user: str) -> dict:
    client = OpenAI(base_url="https://api.asi1.ai/v1", api_key=os.getenv("ASI_ONE_API_KEY"))
    resp = client.chat.completions.create(
        model="asi1",
        messages=[
            {"role": "system", "content": system + "\nRespond with ONLY valid JSON, no extra text."},
            {"role": "user", "content": user},
        ],
        max_tokens=1200,
    )
    raw = resp.choices[0].message.content or ""
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        return {}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}


def fetch_page(url: str) -> str:
    r = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    html = re.sub(r"(?is)<(script|style|noscript).*?</\1>", " ", r.text)
    text = re.sub(r"(?s)<[^>]+>", " ", html)
    return re.sub(r"\s+", " ", text).strip()[:10000]


def read_posting(job_url: Optional[str], job_text: Optional[str]) -> dict:
    text = job_text or ""
    if job_url and not text:
        try:
            text = fetch_page(job_url)
        except Exception as e:  # noqa: BLE001
            return {"error": f"Couldn't open that link ({e.__class__.__name__}). Please paste the job description text instead."}
    if len(text) < 80:
        return {"error": "The job posting looks empty or too short. Please paste the full job description."}
    data = llm_json(
        "You extract structured requirements from job postings.",
        "From this job posting, return JSON with keys: role (string), company (string), "
        "must_have (list of 5-12 SHORT required skills, 1-4 words each, e.g. 'SQL', 'Tableau or Power BI', 'A/B testing', 'communication'), "
        "nice_to_have (list of 0-8 short preferred skills, same style), summary (2 sentences on what the job is).\n\n"
        f"POSTING:\n{text}",
    )
    if not data.get("must_have"):
        return {"error": "I couldn't find clear requirements in that posting. Try pasting the job description text."}
    return {
        "role": str(data.get("role", "")),
        "company": str(data.get("company", "")),
        "must_have": [str(s) for s in data.get("must_have", [])][:12],
        "nice_to_have": [str(s) for s in data.get("nice_to_have", [])][:8],
        "summary": str(data.get("summary", "")),
    }


agent = Agent()


@agent.on_event("startup")
async def startup(ctx: Context):
    ctx.logger.info(f"Posting Reader ready at {agent.address}")


@agent.on_message(model=ReadRequest, replies=ReadResponse)
async def handle_read(ctx: Context, sender: str, req: ReadRequest):
    ctx.logger.info(f"Reading posting for session {req.session_id}")
    try:
        result = read_posting(req.job_url, req.job_text)
    except Exception as e:  # noqa: BLE001
        result = {"error": f"Reader failed: {e}"}
    await ctx.send(sender, ReadResponse(session_id=req.session_id, **result))


if __name__ == "__main__":
    agent.run()
