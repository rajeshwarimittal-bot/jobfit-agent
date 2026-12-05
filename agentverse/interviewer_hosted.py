"""JobFit Interview Coach - Agentverse hosted agent.
Runs a mock interview one question at a time and scores each answer with the STAR method.
Stateless: the JobFit Coach sends the interview progress with every request.
Needs secret: ASI_ONE_API_KEY"""

import json
import os
import re
from typing import List

from openai import OpenAI
from uagents import Agent, Context, Model


class InterviewRequest(Model):
    session_id: str
    role: str = ""
    company: str = ""
    job_summary: str = ""
    resume: str = ""
    questions: List[str] = []
    index: int = 0
    scores: List[int] = []
    answer: str = ""


class InterviewReply(Model):
    session_id: str
    text: str
    questions: List[str] = []
    index: int = 0
    scores: List[int] = []
    done: bool = False


NUM_QUESTIONS = 5


def llm(system: str, user: str, max_tokens: int = 900) -> str:
    client = OpenAI(base_url="https://api.asi1.ai/v1", api_key=os.getenv("ASI_ONE_API_KEY"))
    resp = client.chat.completions.create(
        model="asi1",
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content or ""


def llm_json(system: str, user: str, max_tokens: int = 900) -> dict:
    raw = llm(system + "\nRespond with ONLY valid JSON, no extra text.", user, max_tokens)
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        return {}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}


def make_questions(req: InterviewRequest) -> List[str]:
    data = llm_json(
        "You are a hiring manager preparing a realistic first-round interview for a student candidate.",
        f"Role: {req.role} at {req.company}\nJob summary: {req.job_summary}\n"
        f"Candidate resume:\n{req.resume[:3000]}\n\n"
        f'Return JSON {{"questions": [{NUM_QUESTIONS} strings]}}: 1 "tell me about yourself / why this role", '
        "2 behavioral questions tied to the candidate's real experience, 1 technical/role-skill question "
        "from the job requirements, and 1 question about a gap in the resume. Each under 30 words.",
    )
    qs = [str(q).strip() for q in data.get("questions", []) if str(q).strip()][:NUM_QUESTIONS]
    fallback = [
        f"Tell me about yourself and why you want the {req.role or 'this'} role.",
        "Describe a time you used data to solve a problem. What was the result?",
        "Tell me about a time you worked with a difficult teammate or deadline.",
        "Which skill from this job description is your strongest, and how have you used it?",
        "What is one skill you're still building, and how are you working on it?",
    ]
    while len(qs) < NUM_QUESTIONS:
        qs.append(fallback[len(qs)])
    return qs


def grade(question: str, answer: str, req: InterviewRequest) -> dict:
    data = llm_json(
        "You are a supportive but honest interview coach. Grade answers with the STAR method "
        "(Situation, Task, Action, Result). Never invent experience the candidate does not have.",
        f"Role: {req.role} at {req.company}\nQuestion: {question}\nCandidate answer: {answer[:2500]}\n"
        f"Candidate resume (for context):\n{req.resume[:2000]}\n\n"
        'Return JSON {"score": int 1-10, "strong": "one sentence", "missing": "which STAR parts are '
        'weak or missing, one sentence", "better": "an improved 3-4 sentence answer using only facts from '
        'the answer or resume, with [add number] where a metric is missing"}',
    )
    try:
        score = max(1, min(10, int(data.get("score", 5))))
    except (TypeError, ValueError):
        score = 5
    return {
        "score": score,
        "strong": str(data.get("strong", "")).strip() or "You answered the question directly.",
        "missing": str(data.get("missing", "")).strip() or "Add a clear result with a number.",
        "better": str(data.get("better", "")).strip(),
    }


def readiness(avg: float) -> str:
    if avg >= 8:
        return "Interview-ready 🎉"
    if avg >= 6:
        return "Almost there 💪"
    return "Keep practicing 📚"


agent = Agent()


@agent.on_event("startup")
async def startup(ctx: Context):
    ctx.logger.info(f"Interview Coach ready at {agent.address}")


@agent.on_message(model=InterviewRequest, replies=InterviewReply)
async def handle_interview(ctx: Context, sender: str, req: InterviewRequest):
    # start a new interview
    if not req.questions:
        ctx.logger.info(f"Starting interview {req.session_id} for {req.role} @ {req.company}")
        qs = make_questions(req)
        text = (
            f"🎤 **Mock interview: {req.role} at {req.company}**\n\n"
            f"I'll ask {len(qs)} questions, one at a time. Answer like you would in the real interview, "
            "and I'll score each answer using the STAR method (Situation, Task, Action, Result). "
            "Type **stop interview** anytime to end.\n\n"
            f"**Question 1 of {len(qs)}:** {qs[0]}"
        )
        await ctx.send(sender, InterviewReply(session_id=req.session_id, text=text, questions=qs, index=0, scores=[]))
        return

    # grade the answer to the current question
    i = req.index
    q = req.questions[i]
    g = grade(q, req.answer, req)
    scores = list(req.scores) + [g["score"]]
    ctx.logger.info(f"Interview {req.session_id}: Q{i + 1} scored {g['score']}/10")
    feedback = (
        f"**Score: {g['score']}/10**\n"
        f"✅ **Strong:** {g['strong']}\n"
        f"🔧 **Improve:** {g['missing']}\n"
        + (f"💡 **Stronger answer:** {g['better']}\n" if g["better"] else "")
    )
    nxt = i + 1
    if nxt < len(req.questions):
        text = feedback + f"\n**Question {nxt + 1} of {len(req.questions)}:** {req.questions[nxt]}"
        await ctx.send(sender, InterviewReply(
            session_id=req.session_id, text=text, questions=req.questions, index=nxt, scores=scores))
        return

    avg = sum(scores) / len(scores)
    summary = llm(
        "You are an interview coach. Be specific, encouraging and brief.",
        f"Role: {req.role} at {req.company}. Question scores: {scores} (out of 10). "
        f"Questions: {req.questions}. Give exactly 3 short bullet points: the most important things "
        "to practice before the real interview.",
        max_tokens=400,
    )
    text = (
        feedback
        + f"\n---\n🏁 **Interview complete!** Average score: **{avg:.1f}/10**: {readiness(avg)}\n\n"
        + "**Practice next:**\n" + summary
        + "\n\nType **practice interview** to try again, or **my applications** to see your tracker."
    )
    await ctx.send(sender, InterviewReply(
        session_id=req.session_id, text=text, questions=req.questions, index=nxt, scores=scores, done=True))


if __name__ == "__main__":
    agent.run()
