"""
JobFit Coach - the agent users talk to inside ASI:One (Agent Chat Protocol).

It orchestrates two specialist agents:
  Posting Reader  -> pulls requirements out of the job posting
  Fit Scorer      -> deterministically scores the resume against them
then writes the final coaching report (bullets, cover note, interview prep).

If a specialist doesn't answer within FALLBACK_SECONDS, the coach finishes the
job itself so the user is never left waiting.
"""

import re
import time
from datetime import datetime, timezone
from urllib.parse import quote_plus
from uuid import uuid4

from uagents import Agent, Context, Protocol
from uagents_core.contrib.protocols.chat import (
    ChatAcknowledgement,
    ChatMessage,
    EndSessionContent,
    StartSessionContent,
    TextContent,
    chat_protocol_spec,
)

from shared import (
    COACH_SEED,
    READER_ADDRESS,
    SCORER_ADDRESS,
    ReadRequest,
    ReadResponse,
    ScoreRequest,
    ScoreResponse,
    llm_json,
    llm_text,
    ats_check,
    read_posting,
    score_fit,
)

FALLBACK_SECONDS = 75
URL_RE = re.compile(r"https?://\S+")

agent = Agent(
    name="jobfit_coach",
    seed=COACH_SEED,
    port=8001,
    mailbox=True,
    publish_agent_details=True,
)
chat_proto = Protocol(spec=chat_protocol_spec)

WELCOME = (
    "Hi! I'm **JobFit**, your job application agent.\n\n"
    "Send me **1) a job posting** (link or pasted text) and **2) your resume** (pasted text). "
    "My team of agents will read the posting, score your **fit** and your **ATS readiness** (how well "
    "applicant tracking systems will parse your resume), and give you ATS-friendly bullets, a cover note, "
    "and interview prep.\n\nType 'reset' anytime to start over."
)


# ------------------------------------------------------------------ helpers
def chat(text: str, end: bool = False) -> ChatMessage:
    content = [TextContent(type="text", text=text)]
    if end:
        content.append(EndSessionContent(type="end-session"))
    return ChatMessage(timestamp=datetime.now(timezone.utc), msg_id=uuid4(), content=content)


def new_state() -> dict:
    return {"job_url": None, "job_text": None, "resume": None, "report": None}


def classify(text: str) -> dict:
    """Decide whether a message contains a job posting, a resume, or a question."""
    if len(text) < 60 and not URL_RE.search(text):
        return {"has_job": False, "has_resume": False}
    data = llm_json(
        "You classify messages sent to a job application assistant.",
        "Return JSON {\"has_job\": bool, \"has_resume\": bool}. has_job = the message contains a "
        "job posting/description. has_resume = it contains the sender's resume or work history.\n\n"
        f"MESSAGE:\n{text[:4000]}",
    )
    return {"has_job": bool(data.get("has_job")), "has_resume": bool(data.get("has_resume"))}


def write_report(posting: dict, score: dict, resume: str) -> str:
    return llm_text(
        "You are JobFit, a sharp, honest career coach for students who knows how applicant tracking "
        "systems (ATS) parse resumes. Never invent experience that isn't in the resume. Use short markdown sections.",
        f"""JOB: {posting.get('role')} at {posting.get('company')}
SUMMARY: {posting.get('summary')}
FIT SCORE (computed, do not change): {score['score']}/100
Required skills matched: {score['must_matched']}
Required skills missing: {score['must_missing']}
Preferred matched: {score['nice_matched']}
Preferred missing: {score['nice_missing']}
ATS SCORE (computed, do not change): {score.get('ats_score', 'n/a')}/100
Keywords an ATS would NOT find word-for-word: {score.get('ats_missing', [])}
ATS format checks: {score.get('ats_checks', [])}

RESUME:
{resume[:6000]}

Write the report with these sections:
1. **Fit: {score['score']}/100 | ATS: {score.get('ats_score', 'n/a')}/100** + one-line verdict (apply now / apply after tweaks / stretch role)
2. **What you match** and **Gaps** (with one quick way to close each real gap)
3. **ATS fixes**: list each FIX check with its fix; then "Add these exact keywords (only if true for you)": the missing keywords exactly as the posting writes them, noting which ones the resume already shows in different words
4. **ATS-friendly resume bullets** (4-5): start with an action verb, use the posting's exact keywords, include a number where the resume supports one (otherwise write [add number]), plain text, no invented experience
5. **Skills line to paste**: one comma-separated line using the posting's exact terms for skills the resume supports
6. **Cover note** (4 sentences)
7. **Likely interview questions** (5, with a one-line tip each)
8. **Networking notes**: two LinkedIn connection notes, each under 280 characters: one to a recruiter at the company, one to someone already in this role. Specific to this job and the user's real experience; friendly, no begging.

Do not add a section 9 (it is added automatically). End with: "Reply **ATS resume** for a full ATS-friendly version of your resume." """,
        max_tokens=3000,
    )


def people_links(role: str, company: str, resume: str) -> str:
    """LinkedIn people-search links (no scraping): the user opens them while signed in to LinkedIn."""
    company = (company or "").strip()
    if not company or company.lower() in {"unknown", "n/a", "none", "not specified"}:
        return ""
    role = (role or "").strip()
    short_role = re.sub(r"(?i)\b(intern(ship)?|summer|fall|spring|winter|co-?op|20\d\d)\b|\(.*?\)", "", role)
    short_role = re.sub(r"\s+", " ", short_role).strip(" -,") or role
    base = "https://www.linkedin.com/search/results/people/?keywords="
    items = [
        (f"Recruiters at {company}", f"{company} recruiter"),
        (f"Campus / university recruiters at {company}", f"{company} university recruiter"),
        (f"People already working as {short_role} at {company}", f"{short_role} {company}"),
    ]
    school = re.search(r"(University of [A-Z][A-Za-z]+(?: [A-Z][A-Za-z]+)*|[A-Z][A-Za-z.]+(?: [A-Z][A-Za-z.]+)* (?:State )?University)", resume or "")
    if school:
        items.append((f"{school.group(1)} alumni at {company}", f"{company} {school.group(1)}"))
    links = "\n".join(f"- [{label}]({base}{quote_plus(q)})" for label, q in items)
    return ("\n\n**9. People to reach out to** (opens LinkedIn search; pick 2-3 people and send the notes above)\n"
            + links)


async def finish(ctx: Context, sid: str, p: dict, note: str = ""):
    """Write the final report and send it to the user."""
    report = write_report(p["posting"], p["score"], p["resume"])
    report += people_links(p["posting"].get("role", ""), p["posting"].get("company", ""), p["resume"])
    if note:
        report = f"_{note}_\n\n{report}"
    await ctx.send(p["user"], chat(report))

    state = ctx.storage.get(f"s:{p['user']}") or new_state()
    state["report"] = report
    ctx.storage.set(f"s:{p['user']}", state)

    pending = ctx.storage.get("pending") or {}
    pending.pop(sid, None)
    ctx.storage.set("pending", pending)


def save_pending(ctx: Context, sid: str, p: dict):
    pending = ctx.storage.get("pending") or {}
    pending[sid] = p
    ctx.storage.set("pending", pending)


# ------------------------------------------------------------------ chat with the user
@chat_proto.on_message(ChatMessage)
async def handle_chat(ctx: Context, sender: str, msg: ChatMessage):
    await ctx.send(
        sender,
        ChatAcknowledgement(timestamp=datetime.now(timezone.utc), acknowledged_msg_id=msg.msg_id),
    )
    key = f"s:{sender}"
    state = ctx.storage.get(key) or new_state()

    if any(isinstance(c, StartSessionContent) for c in msg.content):
        state = new_state()

    text = " ".join(c.text for c in msg.content if isinstance(c, TextContent)).strip()
    text = re.sub(r"^(@\S+\s*)+", "", text).strip()  # drop ASI:One @mentions
    if not text:
        ctx.storage.set(key, state)
        return

    ctx.logger.info(f"User message ({len(text)} chars): {text[:300]}")
    ctx.storage.set("debug_last", {"version": "v4", "text": text[:300]})

    if len(text) < 200 and re.search(r"\b(reset|start over|restart|new session|clear)\b", text.lower()):
        ctx.storage.set(key, new_state())
        await ctx.send(sender, chat("Fresh start! " + WELCOME))
        return

    # 1) figure out what the user just sent
    url = URL_RE.search(text)
    try:
        kind = classify(text)
    except Exception as e:  # noqa: BLE001
        ctx.logger.error(f"classify failed: {e}")
        kind = {"has_job": False, "has_resume": False}

    # keyword backup in case the LLM classifier misreads a message
    low = text.lower()
    if len(text) > 250 and re.search(r"\b(requirements?|qualifications?|responsibilities|job posting|job description|preferred)\b", low):
        kind["has_job"] = True
    if len(text) > 150 and re.search(r"\b(my resume|resume:|cv:|education:|work experience)\b", low):
        kind["has_resume"] = True
    if kind["has_job"] and kind["has_resume"] and "resume" not in low:
        kind["has_resume"] = False

    got_new = False
    if url:
        state["job_url"], state["job_text"], got_new = url.group(0).rstrip(").,"), None, True
    if kind["has_job"] and not url:
        state["job_text"], state["job_url"], got_new = text, None, True
    if kind["has_resume"]:
        state["resume"], got_new = text, True
    ctx.storage.set(key, state)

    have_job = state["job_url"] or state["job_text"]

    # 2) decide what to do
    if got_new and have_job and state["resume"]:
        sid = str(uuid4())
        save_pending(ctx, sid, {
            "user": sender, "started": time.time(), "stage": "reading",
            "job_url": state["job_url"], "job_text": state["job_text"], "resume": state["resume"],
        })
        await ctx.send(sender, chat(
            "Got it! 🔍 My **Posting Reader** agent is pulling out the job requirements, then my "
            "**Fit Scorer** agent will check your resume against them. This takes about 30 seconds..."
        ))
        await ctx.send(READER_ADDRESS, ReadRequest(
            session_id=sid, job_url=state["job_url"], job_text=state["job_text"]))
        return

    if got_new and have_job:
        await ctx.send(sender, chat("Thanks, I have the job posting. ✅ Now paste your **resume** (plain text is fine)."))
        return
    if got_new and state["resume"]:
        await ctx.send(sender, chat("Thanks, I have your resume. ✅ Now send the **job posting** (a link or the pasted description)."))
        return

    if state.get("report"):
        answer = llm_text(
            "You are JobFit, a concise career coach. Answer the follow-up using the previous report and resume. "
            "Never invent experience. If the user asks for an ATS resume, write a complete plain-text, single-column "
            "resume: name and contact line, then the standard headings Summary, Skills, Experience, Projects, Education; "
            "bullets start with action verbs, use the posting's exact keywords from the report where true, keep real "
            "numbers and write [add number] where one is missing; no tables, columns, icons or graphics.",
            f"PREVIOUS REPORT:\n{state['report']}\n\nRESUME:\n{(state['resume'] or '')[:4000]}\n\nQUESTION: {text}",
        )
        await ctx.send(sender, chat(answer))
        return

    await ctx.send(sender, chat(WELCOME))


@chat_proto.on_message(ChatAcknowledgement)
async def handle_ack(ctx: Context, sender: str, msg: ChatAcknowledgement):
    pass


# ------------------------------------------------------------------ replies from specialist agents
@agent.on_message(model=ReadResponse)
async def on_read(ctx: Context, sender: str, resp: ReadResponse):
    pending = ctx.storage.get("pending") or {}
    p = pending.get(resp.session_id)
    if not p or p["stage"] != "reading":
        return
    if resp.error:
        pending.pop(resp.session_id, None)
        ctx.storage.set("pending", pending)
        await ctx.send(p["user"], chat(f"⚠️ {resp.error}"))
        return
    p["posting"] = resp.dict()
    p["stage"] = "scoring"
    save_pending(ctx, resp.session_id, p)
    ctx.logger.info(f"Posting read: {resp.role} @ {resp.company}. Sending to scorer.")
    await ctx.send(SCORER_ADDRESS, ScoreRequest(
        session_id=resp.session_id, must_have=resp.must_have,
        nice_to_have=resp.nice_to_have, resume_text=p["resume"]))


@agent.on_message(model=ScoreResponse)
async def on_score(ctx: Context, sender: str, resp: ScoreResponse):
    pending = ctx.storage.get("pending") or {}
    p = pending.get(resp.session_id)
    if not p or p["stage"] != "scoring":
        return
    p["score"] = resp.dict()
    p["stage"] = "writing"
    save_pending(ctx, resp.session_id, p)
    await finish(ctx, resp.session_id, p)


# ------------------------------------------------------------------ safety net
@agent.on_interval(period=15.0)
async def fallback(ctx: Context):
    pending = ctx.storage.get("pending") or {}
    for sid, p in list(pending.items()):
        if p.get("stage") == "writing" or time.time() - p["started"] < FALLBACK_SECONDS:
            continue
        ctx.logger.warning(f"Specialist timed out for {sid}; finishing locally.")
        try:
            if "posting" not in p:
                posting = read_posting(p.get("job_url"), p.get("job_text"))
                if posting.get("error"):
                    pending.pop(sid, None)
                    ctx.storage.set("pending", pending)
                    await ctx.send(p["user"], chat(f"⚠️ {posting['error']}"))
                    continue
                p["posting"] = posting
            post = p["posting"]
            p["score"] = score_fit(post["must_have"], post["nice_to_have"], p["resume"])
            p["score"].update(ats_check(post["must_have"], post["nice_to_have"], p["resume"]))
            p["stage"] = "writing"
            save_pending(ctx, sid, p)
            await finish(ctx, sid, p, note="(A helper agent was slow, so I finished this one myself.)")
        except Exception as e:  # noqa: BLE001
            ctx.logger.error(f"Fallback failed: {e}")
            pending.pop(sid, None)
            ctx.storage.set("pending", pending)
            await ctx.send(p["user"], chat("Sorry, something went wrong. Please send the posting and resume again."))


@agent.on_event("startup")
async def startup(ctx: Context):
    ctx.logger.info(f"JobFit Coach ready at {agent.address}")
    ctx.logger.info(f"Reader: {READER_ADDRESS}")
    ctx.logger.info(f"Scorer: {SCORER_ADDRESS}")


agent.include(chat_proto, publish_manifest=True)

if __name__ == "__main__":
    agent.run()
