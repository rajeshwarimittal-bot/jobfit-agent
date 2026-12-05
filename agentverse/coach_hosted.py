"""
JobFit Coach - Agentverse hosted agent. Users chat with this one in ASI:One.
Orchestrates the Posting Reader and Fit Scorer agents, then writes the report.
If a helper agent doesn't answer in time, it finishes the job itself.
Needs secret: ASI_ONE_API_KEY
"""

import json
import os
import re
import time
from datetime import datetime, timezone
from typing import List, Optional
from urllib.parse import quote_plus
from uuid import uuid4

import requests
from openai import OpenAI
from uagents import Agent, Context, Model, Protocol
from uagents_core.contrib.protocols.chat import (
    ChatAcknowledgement,
    ChatMessage,
    EndSessionContent,
    StartSessionContent,
    TextContent,
    chat_protocol_spec,
)

try:  # ASI:One interactive cards ride on MetadataContent (Agent Chat Protocol 0.3.0)
    from uagents_core.contrib.protocols.chat import MetadataContent
except Exception:  # noqa: BLE001
    MetadataContent = None

try:  # Agent Payment Protocol (seller role)
    from uagents_core.contrib.protocols.payment import (
        CancelPayment,
        CommitPayment,
        CompletePayment,
        Funds,
        RejectPayment,
        RequestPayment,
        payment_protocol_spec,
    )
except Exception:  # noqa: BLE001
    payment_protocol_spec = None

# Premium recruiter outreach pack, paid in TESTNET FET (no real money) for the demo
PREMIUM_FET = "0.5"
PREMIUM_AFET = 500_000_000_000_000_000  # 0.5 FET in atestfet
FET_NETWORK = "stable-testnet"
FET_REST = "https://rest-dorado.fetch.ai"

READER_ADDRESS = "agent1qvqpyr9tm3vylgz2mjn723afju9lwzgcu5uzntwwup94dk3tzsunv49p4qf"
SCORER_ADDRESS = "agent1q2e8cfspg2reqjpdcd6ute673htr3uqwvhyu96rlx96z5dwz8nru5lm6r4e"
INTERVIEWER_ADDRESS = "agent1qvkg9ck0pe6uf02pmy6z96gv2r9gl9jun4mlwzspu40p8xnvketq785wljz"

FALLBACK_SECONDS = 75
URL_RE = re.compile(r"https?://\S+")


# ---------------- messages shared with the helper agents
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


class ScoreRequest(Model):
    session_id: str
    must_have: List[str]
    nice_to_have: List[str]
    resume_text: str


class ScoreResponse(Model):
    session_id: str
    score: int
    must_matched: List[str]
    must_missing: List[str]
    nice_matched: List[str]
    nice_missing: List[str]
    ats_score: int = 0
    ats_missing: List[str] = []
    ats_checks: List[str] = []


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



# ---------------- LLM helpers
def asi_client():
    return OpenAI(base_url="https://api.asi1.ai/v1", api_key=os.getenv("ASI_ONE_API_KEY"))


def llm_text(system: str, user: str, max_tokens: int = 2000) -> str:
    resp = asi_client().chat.completions.create(
        model="asi1",
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content or ""


def llm_json(system: str, user: str, max_tokens: int = 1200) -> dict:
    raw = llm_text(system + "\nRespond with ONLY valid JSON, no extra text.", user, max_tokens)
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        return {}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}


# ---------------- Posting Reader logic (used as fallback)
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


# ---------------- Fit Scorer logic (used as fallback)
FILLER = {
    "strong", "skills", "skill", "experience", "experienced", "with", "currently", "pursuing",
    "degree", "related", "field", "knowledge", "of", "in", "a", "an", "the", "and", "proficiency",
    "proficient", "familiarity", "familiar", "ability", "to", "using", "working", "excellent",
    "solid", "good", "basic", "advanced", "years", "year", "or", "for", "on", "tools", "tool",
    "understanding", "demonstrated", "hands", "similar", "equivalent", "etc",
}

SYNONYMS = {
    "ml": ["machine learning"],
    "machine learning": ["ml"],
    "power bi": ["powerbi"],
    "excel": ["microsoft excel", "spreadsheets"],
    "sql": ["mysql", "postgresql", "postgres", "sql server", "sqlite"],
    "javascript": ["js"],
    "communication": ["presented", "presentation", "communicat"],
    "presentation": ["presented", "presenting"],
    "python": ["pandas", "numpy"],
    "data visualization": ["tableau", "power bi", "dashboards"],
    "visualization": ["tableau", "power bi", "dashboard"],
    "ab": ["a/b", "experiment"],
    "statistics": ["statistical", "regression"],
}


def _word_in(term: str, text: str) -> bool:
    if re.search(r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])", text):
        return True
    # light stemming: build/built, dashboard/dashboards, analyze/analysis, manager/managers
    if " " not in term and len(term) >= 4:
        stem = term[: max(4, len(term) - 3)]
        return re.search(r"(?<![a-z0-9])" + re.escape(stem), text) is not None
    return False


def _alt_match(alt: str, resume: str) -> bool:
    alt = alt.strip()
    if not alt:
        return False
    if _word_in(alt, resume) or any(s in resume for s in SYNONYMS.get(alt, [])):
        return True
    tokens = [t for t in re.findall(r"[a-z0-9+#]+", alt) if len(t) > 1 and t not in FILLER]
    if not tokens:
        return False
    hits = sum(1 for t in tokens if _word_in(t, resume) or any(s in resume for s in SYNONYMS.get(t, [])))
    return hits / len(tokens) >= 0.66


def _has_skill(skill: str, resume: str) -> bool:
    """A skill matches if any of its alternatives ("Tableau or Power BI") matches.
    Text in parentheses is treated as detail, and filler words are ignored."""
    s = skill.lower().replace("a/b", "ab")
    main = s.split("(")[0]
    alts = [a for a in re.split(r"\bor\b|/|,|;", main) if a.strip()] or [main]
    return any(_alt_match(a, resume) for a in alts)


def score_fit(must_have: List[str], nice_to_have: List[str], resume_text: str) -> dict:
    resume = resume_text.lower()
    mm = [s for s in must_have if _has_skill(s, resume)]
    mx = [s for s in must_have if s not in mm]
    nm = [s for s in nice_to_have if _has_skill(s, resume)]
    nx = [s for s in nice_to_have if s not in nm]
    must_frac = len(mm) / len(must_have) if must_have else 0
    if nice_to_have:
        score = 0.7 * must_frac + 0.3 * (len(nm) / len(nice_to_have))
    else:
        score = must_frac
    return {
        "score": round(score * 100),
        "must_matched": mm,
        "must_missing": mx,
        "nice_matched": nm,
        "nice_missing": nx,
    }


ACTION_VERBS = (
    "led|built|developed|created|analyzed|analysed|designed|managed|improved|increased|reduced|"
    "automated|launched|implemented|presented|wrote|delivered|optimized|streamlined|coordinated|"
    "organized|tracked|cleaned|forecasted|modeled|researched|trained|negotiated|resolved|supported"
)
METRIC_RE = (
    r"\d+(?:\.\d+)?\s?%|\$\s?\d[\d,]*|\b\d[\d,]*\+?\s(?:users|customers|clients|reports|dashboards|"
    r"hours|students|people|projects|stores|records|rows|employees|members|accounts|orders|tickets|"
    r"items|teams|sites|campaigns|products|sessions)\b"
)


def _exact_keyword(skill: str, resume: str) -> bool:
    """ATS-style literal match: every meaningful word must appear exactly (no stems or synonyms)."""
    s = skill.lower().split("(")[0]
    alts = [a.strip() for a in re.split(r"\bor\b|,|;", s) if a.strip()] or [s]
    for alt in alts:
        if re.search(r"(?<![a-z0-9])" + re.escape(alt) + r"(?![a-z0-9])", resume):
            return True
        tokens = [t for t in re.findall(r"[a-z0-9+#/]+", alt) if len(t) > 1 and t not in FILLER]
        if tokens and all(re.search(r"(?<![a-z0-9])" + re.escape(t) + r"(?![a-z0-9])", resume) for t in tokens):
            return True
    return False


def ats_check(must_have: List[str], nice_to_have: List[str], resume_text: str) -> dict:
    """Approximate how an applicant tracking system would read this resume for this job."""
    r = resume_text.lower()
    terms = list(must_have) + list(nice_to_have)
    missing = [t for t in terms if not _exact_keyword(t, r)]
    coverage = (len(terms) - len(missing)) / len(terms) if terms else 0

    words = len(re.findall(r"\w+", resume_text))
    checks = [
        ("Email address", bool(re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", resume_text)),
         "Add a professional email at the top."),
        ("Phone number", bool(re.search(r"\+?\d[\d\s().-]{8,}\d", resume_text)),
         "Add a phone number at the top."),
        ("'Experience' heading", bool(re.search(r"\b(experience|employment|work history)\b", r)),
         "Use a standard heading: Experience."),
        ("'Education' heading", "education" in r, "Use a standard heading: Education."),
        ("'Skills' heading", bool(re.search(r"\bskills\b", r)), "Add a Skills section listing tools by name."),
        ("Numbers that show results", len(re.findall(METRIC_RE, r)) >= 3,
         "Add numbers to at least 3 bullets (%, $, counts)."),
        ("Bullets start with action verbs", len(re.findall(r"\b(" + ACTION_VERBS + r")\b", r)) >= 4,
         "Start bullets with verbs like Built, Analyzed, Led."),
        ("Length (200-900 words)", 200 <= words <= 900,
         f"Resume text is {words} words; aim for 200-900 (about one page)."),
        ("No 'I/my' in bullets", len(re.findall(r"\b(i|my|me)\b", r)) <= 2,
         "Remove 'I/my'; write bullets without pronouns."),
    ]
    passed = sum(1 for _, ok, _ in checks if ok)
    score = round(60 * coverage + 40 * passed / len(checks))
    return {
        "ats_score": score,
        "ats_missing": missing,
        "ats_checks": [("PASS " if ok else "FIX ") + name + ("" if ok else " -> " + fix) for name, ok, fix in checks],
    }


agent = Agent()
chat_proto = Protocol(spec=chat_protocol_spec)
try:
    payment_proto = Protocol(spec=payment_protocol_spec, role="seller") if payment_protocol_spec else None
except Exception:  # noqa: BLE001  (older uagents without protocol roles)
    payment_proto = None


def wallet_address() -> str:
    try:
        return str(agent.wallet.address())
    except Exception:  # noqa: BLE001
        return ""


def verify_fet_payment(tx_hash: str, recipient: str) -> bool:
    """Check on the Fetch.ai testnet ledger that tx_hash sent >= PREMIUM_FET to recipient."""
    try:
        r = requests.get(f"{FET_REST}/cosmos/tx/v1beta1/txs/{tx_hash}", timeout=15)
        if r.status_code != 200:
            return False
        data = r.json()
        if data.get("tx_response", {}).get("code", 1) != 0:
            return False
        for m in data.get("tx", {}).get("body", {}).get("messages", []):
            if m.get("@type", "").endswith("MsgSend") and m.get("to_address") == recipient:
                for coin in m.get("amount", []):
                    if coin.get("denom") in ("atestfet", "afet") and int(coin.get("amount", "0")) >= PREMIUM_AFET:
                        return True
    except Exception:  # noqa: BLE001
        return False
    return False


def outreach_pack(posting: dict, resume: str) -> str:
    return llm_text(
        "You are a career coach writing a recruiter outreach pack for a student. Use ONLY facts from the resume; "
        "write [add detail] where a fact is missing. Plain markdown, concise.",
        f"ROLE: {posting.get('role', '')} at {posting.get('company', '')}\n"
        f"JOB SUMMARY: {posting.get('summary', '')}\n\nRESUME:\n{resume[:3500]}\n\n"
        "Write: 1) a 120-word cold email to the hiring manager with a subject line, 2) a 300-character LinkedIn "
        "connection note for a recruiter, 3) a follow-up email for 7 days later, 4) a thank-you note after an "
        "interview, 5) a 2-week outreach schedule as a short table (Day | Action).",
        1500,
    )

WELCOME = (
    "Hi! I'm **JobFit**, your job application agent.\n\n"
    "Send me **1) a job posting** (link or pasted text) and **2) your resume** (pasted text). "
    "My team of agents will read the posting, score your **fit** and your **ATS readiness** (how well "
    "applicant tracking systems will parse your resume), and give you ATS-friendly bullets, a cover note, "
    "and interview prep. Then type **practice interview** for a mock interview, or **my applications** "
    "to see your job tracker.\n\nType 'reset' anytime to start over."
)


# ------------------------------------------------------------------ helpers
def chat(text: str, end: bool = False) -> ChatMessage:
    content = [TextContent(type="text", text=text)]
    if end:
        content.append(EndSessionContent(type="end-session"))
    return ChatMessage(timestamp=datetime.now(timezone.utc), msg_id=uuid4(), content=content)


def card(narration: str, kind: str, payload: dict) -> ChatMessage:
    """Chat message with an ASI:One interactive card (falls back to plain text)."""
    content = [TextContent(type="text", text=narration)]
    if MetadataContent is not None:
        content.append(MetadataContent(type="metadata", metadata={
            "card_protocol_version": "1",
            "requires_card_interaction": "true",
            "card_kind": kind,
            "card_payload": json.dumps(payload),
        }))
    return ChatMessage(timestamp=datetime.now(timezone.utc), msg_id=uuid4(), content=content)


def next_steps_card(posting: dict, score: dict) -> ChatMessage:
    must = len(score.get("must_matched", []))
    total = must + len(score.get("must_missing", []))
    role = posting.get("role") or "This role"
    company = posting.get("company") or ""
    return card(
        "What would you like to do next? Tap an option, or just type it.",
        "detail",
        {
            "title": f"{role} at {company}" if company else role,
            "summary_rows": [
                {"label": "Fit score", "value": f"{score.get('score', 0)}/100"},
                {"label": "ATS score", "value": f"{score.get('ats_score', 0)}/100"},
                {"label": "Required skills", "value": f"{must}/{total} matched"},
            ],
            "ctas": [
                {"label": "Practice interview", "selection": {"action": "practice_interview"}, "primary": True},
                {"label": "ATS-friendly resume", "selection": {"action": "ats_resume"}},
                {"label": "My applications", "selection": {"action": "my_applications"}},
                {"label": "Premium outreach pack", "selection": {"action": "premium"}},
            ],
        },
    )


NEXT_STATUS = {
    "analyzed": ("Mark as applied", "mark_applied", "info"),
    "applied": ("Got an interview", "mark_interviewing", "success"),
    "interviewing": ("Got an offer", "mark_offer", "warning"),
}


def tracker_card(apps: list) -> ChatMessage:
    text = tracker_table(apps)
    items = []
    for i, a in enumerate(sorted(apps, key=lambda x: x["updated"], reverse=True)[:8]):
        status = a.get("status", "analyzed")
        label, action, variant = NEXT_STATUS.get(status, ("Remove from list", "noop", "info"))
        fit = "-" if a.get("fit") is None else a["fit"]
        ats = "-" if a.get("ats") is None else a["ats"]
        item = {
            "id": f"app_{i}",
            "title": a["company"],
            "subtitle": a.get("role") or "-",
            "badges": [{"label": status.title(), "variant": variant}],
            "secondary_text": f"Fit {fit} · ATS {ats}",
        }
        if action != "noop":
            item["primary_cta"] = {"label": label, "selection": {"action": action, "company": a["company"]}}
        items.append(item)
    if not items:
        return chat(text)
    return card(text, "carousel", {"title": "Your applications", "subtitle": "Tap to update a status", "items": items})


CARD_ACTIONS = {
    "practice_interview": "practice interview",
    "ats_resume": "ATS resume",
    "my_applications": "my applications",
    "premium": "premium",
}
STATUS_ACTIONS = {"mark_applied": "applied to", "mark_interviewing": "got an interview at", "mark_offer": "got an offer from"}


def translate_card_reply(text: str, apps: list) -> str:
    """Turn an ASI:One card click (JSON or planner prose) back into a JobFit command."""
    data = None
    t = text.strip()
    if t.startswith("{"):
        try:
            data = json.loads(t)
        except ValueError:
            data = None
    if isinstance(data, dict):
        sel = data.get("selection") if isinstance(data.get("selection"), dict) else data
        action = str(sel.get("action", ""))
        company = str(sel.get("company", "")).strip()
    else:
        m = re.search(r"\b(practice_interview|ats_resume|my_applications|premium|mark_applied|mark_interviewing|mark_offer)\b", t)
        if not m:
            return text
        action, company = m.group(1), ""
        for a in apps:
            if a["company"].lower() in t.lower():
                company = a["company"]
                break
    if action in CARD_ACTIONS:
        return CARD_ACTIONS[action]
    if action in STATUS_ACTIONS and company:
        return f"{STATUS_ACTIONS[action]} {company}"
    return text


def new_state() -> dict:
    return {"job_url": None, "job_text": None, "resume": None, "report": None}


RESUME_SIGNALS = [
    r"\beducation\b", r"\bexperience\b", r"\bskills\b", r"\bgpa\b",
    r"[\w.]*@[\w-]+\.(com|edu|org|net)|linkedin\.com/in/",
    r"\b(b\.s\.|b\.a\.|bachelor|master'?s|m\.s\.|university|college)\b",
    r"\b(projects?|certifications?|leadership|relevant courses?)\b",
    r"\b(19|20)\d\d\s*[-–—]\s*((19|20)\d\d|present)\b",
]
JOB_SIGNALS = [
    r"\b(required|preferred|minimum|basic) qualifications\b|\brequirements:",
    r"\bresponsibilities\b|what you('|’)ll (do|contribute|bring)",
    r"\bequal (employment )?opportunity\b",
    r"\b(compensation|benefits|salary|pay range)\b",
    r"\b(we are|we're) (looking|seeking|hiring)\b|\bjoin (our|the) team\b",
    r"\bthis (role|position)\b",
    r"\b(apply|applicants?|candidates?)\b",
    r"\b(about the (job|role)|job description)\b",
]

def is_interview_request(low: str) -> bool:
    """Forgiving match for 'practice interview' (typos like 'pratice', 'practise' included)."""
    if len(low) > 60 or "interview" not in low:
        return False
    if re.search(r"\b(got|have|had|scheduled)\b.*\binterview\s+(at|with|for)\b", low):
        return False  # tracker update, not a mock interview
    if re.search(r"\b(stop|end|quit|cancel)\b", low):
        return False
    return bool(re.search(r"\b(pr\w*c\w*|pra\w*|mock|start|begin|do|run|prep\w*|interview\s+me|let'?s)\b", low)
                or low.strip() == "interview")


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
1. **Verdict:** one line (apply now / apply after tweaks / stretch role). Do NOT repeat the fit or ATS numbers; a scorecard with them is shown above your text.
2. **What you match** and **Gaps** (with one quick way to close each real gap)
3. **ATS fixes**: list each FIX check with its fix; then "Add these exact keywords (only if true for you)": the missing keywords exactly as the posting writes them, noting which ones the resume already shows in different words
4. **ATS-friendly resume bullets** (4-5): start with an action verb, use the posting's exact keywords, include a number where the resume supports one (otherwise write [add number]), plain text, no invented experience
5. **Skills line to paste**: one comma-separated line using the posting's exact terms for skills the resume supports
6. **Cover note** (4 sentences)
7. **Likely interview questions** (5, with a one-line tip each)
8. **Networking notes**: two LinkedIn connection notes, each under 280 characters: one to a recruiter at the company, one to someone already in this role. Specific to this job and the user's real experience; friendly, no begging.

Do not add a section 9 (it is added automatically). End with: "Next: reply **ATS resume** for an ATS-friendly resume, **practice interview** for a mock interview with scoring, or **my applications** to see your tracker." """,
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


# ------------------------------------------------------------------ application tracker
STATUS_EMOJI = {"analyzed": "🔍", "applied": "📨", "interviewing": "🎤", "offer": "🎉", "rejected": "❌"}
STATUS_PATTERNS = [
    ("applied", r"^(?:i\s+)?(?:just\s+)?applied\s+(?:to|at|for)?\s*(.+)$"),
    ("interviewing", r"^(?:i\s+)?(?:got|have)\s+(?:an?\s+)?interview\s+(?:at|with|for)\s+(.+)$"),
    ("offer", r"^(?:i\s+)?(?:got|received)\s+(?:an?\s+)?offer\s+(?:from|at)\s+(.+)$"),
    ("rejected", r"^(?:i\s+)?(?:got\s+)?rejected\s+(?:by|from|at)?\s*(.+)$"),
]


def load_apps(ctx: Context, sender: str) -> list:
    return ctx.storage.get(f"apps:{sender}") or []


def save_apps(ctx: Context, sender: str, apps: list):
    ctx.storage.set(f"apps:{sender}", apps[-50:])


def record_application(ctx: Context, sender: str, posting: dict, score: dict):
    apps = load_apps(ctx, sender)
    company = (posting.get("company") or "Unknown company").strip()
    role = (posting.get("role") or "Unknown role").strip()
    for a in apps:
        if a["company"].lower() == company.lower() and a["role"].lower() == role.lower():
            a.update({"fit": score.get("score", 0), "ats": score.get("ats_score", 0), "updated": time.time()})
            break
    else:
        apps.append({"company": company, "role": role, "fit": score.get("score", 0),
                     "ats": score.get("ats_score", 0), "status": "analyzed",
                     "added": time.time(), "updated": time.time(), "applied_at": None})
    save_apps(ctx, sender, apps)


def update_status(ctx: Context, sender: str, status: str, name: str) -> str:
    name = name.strip(" .!").strip()
    apps = load_apps(ctx, sender)
    match = [a for a in apps if name.lower() in a["company"].lower() or a["company"].lower() in name.lower()]
    if match:
        a = max(match, key=lambda x: x["updated"])
    else:
        a = {"company": name.title(), "role": "-", "fit": None, "ats": None, "status": "analyzed",
             "added": time.time(), "updated": time.time(), "applied_at": None}
        apps.append(a)
    a["status"] = status
    a["updated"] = time.time()
    if status == "applied":
        a["applied_at"] = time.time()
    save_apps(ctx, sender, apps)
    tips = {
        "applied": "I'll remind you to follow up in 7 days. Tip: message a recruiter now using the LinkedIn notes from your report.",
        "interviewing": "Type **practice interview** to rehearse for it now.",
        "offer": "Huge congrats! Compare offers carefully before you accept.",
        "rejected": "Sorry! Every rejection is practice. Ask for feedback and keep going.",
    }
    return (f"{STATUS_EMOJI[status]} Updated **{a['company']}** to **{status}**. {tips[status]}\n\n"
            + tracker_table(apps))


def tracker_table(apps: list) -> str:
    if not apps:
        return ("Your tracker is empty. Send a job posting and your resume, and I'll add the job automatically.")
    now = time.time()
    rows = ["| | Company | Role | Fit | ATS | Status |", "|---|---|---|---|---|---|"]
    reminders = []
    for a in sorted(apps, key=lambda x: x["updated"], reverse=True):
        fit = "-" if a.get("fit") is None else f"{a['fit']}"
        ats = "-" if a.get("ats") is None else f"{a['ats']}"
        rows.append(f"| {STATUS_EMOJI.get(a['status'], '•')} | {a['company']} | {a['role']} | {fit} | {ats} | {a['status']} |")
        if a["status"] == "applied" and a.get("applied_at") and now - a["applied_at"] > 7 * 86400:
            days = int((now - a["applied_at"]) // 86400)
            reminders.append(f"⏰ **Follow up with {a['company']}**: you applied {days} days ago.")
        if a["status"] == "analyzed" and a.get("fit") and a["fit"] >= 60:
            reminders.append(f"👉 **{a['company']}** is a good fit ({a['fit']}/100). Apply, then tell me \"applied to {a['company']}\".")
    counts = {}
    for a in apps:
        counts[a["status"]] = counts.get(a["status"], 0) + 1
    summary = " · ".join(f"{STATUS_EMOJI.get(k, '')} {v} {k}" for k, v in counts.items())
    out = "📋 **Your applications**\n\n" + "\n".join(rows) + f"\n\n{summary}"
    if reminders:
        out += "\n\n" + "\n".join(reminders[:5])
    out += ("\n\nUpdate me anytime: \"applied to Acme\", \"got an interview at Acme\", "
            "\"got an offer from Acme\", \"rejected by Acme\".")
    return out



def _bar(n) -> str:
    try:
        n = max(0, min(100, int(n)))
    except (TypeError, ValueError):
        n = 0
    full = round(n / 10)
    return "🟩" * full + "⬜" * (10 - full)


def scorecard(posting: dict, score: dict) -> str:
    fit = score.get("score", 0) or 0
    ats = score.get("ats_score", 0) or 0
    must = len(score.get("must_matched", []))
    must_total = must + len(score.get("must_missing", []))
    role = posting.get("role") or "This role"
    company = posting.get("company") or ""
    title = f"{role} at {company}" if company else role
    return (f"## 🎯 {title}\n\n"
            "| Score | | |\n|---|---|---|\n"
            f"| **Fit** | **{fit}/100** | {_bar(fit)} |\n"
            f"| **ATS** | **{ats}/100** | {_bar(ats)} |\n"
            f"| **Required skills** | **{must}/{must_total}** matched | |\n\n---\n\n")


async def finish(ctx: Context, sid: str, p: dict, note: str = ""):
    """Write the final report and send it to the user."""
    report = scorecard(p["posting"], p["score"]) + write_report(p["posting"], p["score"], p["resume"])
    report += people_links(p["posting"].get("role", ""), p["posting"].get("company", ""), p["resume"])
    if note:
        report = f"_{note}_\n\n{report}"
    await ctx.send(p["user"], chat(report))
    try:
        await ctx.send(p["user"], next_steps_card(p["posting"], p["score"]))
    except Exception as e:  # noqa: BLE001
        ctx.logger.error(f"card failed: {e}")

    state = ctx.storage.get(f"s:{p['user']}") or new_state()
    state["report"] = report
    state["posting"] = p["posting"]
    state["interview"] = None
    ctx.storage.set(f"s:{p['user']}", state)
    try:
        record_application(ctx, p["user"], p["posting"], p["score"])
    except Exception as e:  # noqa: BLE001
        ctx.logger.error(f"tracker update failed: {e}")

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
    if text and ("{" in text[:3] or "_" in text):
        translated = translate_card_reply(text, load_apps(ctx, sender))
        if translated != text:
            ctx.logger.info(f"Card reply -> {translated}")
            text = translated
    if not text:
        ctx.storage.set(key, state)
        return

    ctx.logger.info(f"User message ({len(text)} chars): {text[:300]}")
    ctx.storage.set("debug_last", {"version": "v4", "text": text[:300]})

    if len(text) < 200 and re.search(r"\b(reset|start over|restart|new session|clear)\b", text.lower()):
        ctx.storage.set(key, new_state())
        await ctx.send(sender, chat("Fresh start! " + WELCOME))
        return

    low_short = text.lower().strip(" .!?") if len(text) < 160 else ""

    # ---- mock interview in progress: treat the message as an answer
    iv = state.get("interview")
    if iv and iv.get("active"):
        if re.search(r"\b(stop|end|quit|cancel)\s+(the\s+)?interview\b", low_short):
            state["interview"] = None
            ctx.storage.set(key, state)
            await ctx.send(sender, chat("Interview stopped. Type **practice interview** to start again anytime."))
            return
        sid = str(uuid4())
        ctx.storage.set(f"iv:{sid}", sender)
        post = state.get("posting") or {}
        await ctx.send(INTERVIEWER_ADDRESS, InterviewRequest(
            session_id=sid, role=post.get("role", ""), company=post.get("company", ""),
            job_summary=post.get("summary", ""), resume=(state.get("resume") or "")[:3000],
            questions=iv["questions"], index=iv["index"], scores=iv["scores"], answer=text))
        await ctx.send(sender, chat("📝 Got your answer. My **Interview Coach** agent is scoring it..."))
        return

    # ---- start a mock interview
    if low_short and is_interview_request(low_short):
        if not state.get("posting"):
            await ctx.send(sender, chat("Send me a job posting and your resume first, then type **practice interview** "
                                        "and I'll interview you for that exact role."))
            return
        sid = str(uuid4())
        ctx.storage.set(f"iv:{sid}", sender)
        post = state["posting"]
        await ctx.send(INTERVIEWER_ADDRESS, InterviewRequest(
            session_id=sid, role=post.get("role", ""), company=post.get("company", ""),
            job_summary=post.get("summary", ""), resume=(state.get("resume") or "")[:3000]))
        await ctx.send(sender, chat("🎤 Calling my **Interview Coach** agent to prepare questions for "
                                    f"**{post.get('role', 'this role')}** at **{post.get('company', 'the company')}**..."))
        return

    # ---- manual payment proof: "paid <tx hash>"
    m_paid = re.match(r"^paid\s+([a-f0-9]{64})$", low_short) if low_short else None
    if m_paid:
        ref = ctx.storage.get(f"paylast:{sender}")
        pending = ctx.storage.get(f"pay:{ref}") if ref else None
        if not pending:
            await ctx.send(sender, chat("I don't have an open payment request for you. Type **premium** first."))
            return
        tx = m_paid.group(1).upper()
        if not verify_fet_payment(tx, pending["recipient"]):
            await ctx.send(sender, chat(f"⚠️ I couldn't find a {PREMIUM_FET} testnet FET transfer to my wallet in that transaction yet. "
                                        "Check the hash, wait a few seconds, and try again."))
            return
        ctx.storage.set(f"pay:{ref}", None)
        pack = outreach_pack(state.get("posting") or {}, state.get("resume") or "")
        await ctx.send(sender, chat("✅ Payment verified on the Fetch.ai testnet. Here is your **premium outreach pack**:\n\n" + pack))
        return

    # ---- premium recruiter outreach pack (Agent Payment Protocol, testnet FET)
    if low_short and re.search(r"\b(premium|outreach pack|unlock|upgrade)\b", low_short):
        if payment_proto is None:
            await ctx.send(sender, chat("Premium isn't available on this server yet."))
            return
        if not state.get("posting"):
            await ctx.send(sender, chat("Send a job posting and your resume first, then type **premium** for your outreach pack."))
            return
        ref = str(uuid4())
        recipient = wallet_address() or str(agent.address)
        ctx.storage.set(f"pay:{ref}", {"user": sender, "recipient": recipient, "created": time.time()})
        ctx.storage.set(f"paylast:{sender}", ref)
        await ctx.send(sender, chat(
            f"💎 **Premium recruiter outreach pack** for **{state['posting'].get('role', 'this role')}**: a cold email "
            "to the hiring manager, a LinkedIn note, follow-up and thank-you emails, and a 2-week outreach schedule.\n\n"
            f"Price: **{PREMIUM_FET} testnet FET** (Fetch.ai test network, no real money). Approve the payment request to unlock it.\n\n"
            f"No payment button? Send {PREMIUM_FET} testnet FET to `{recipient}` from any Fetch testnet wallet, then reply "
            "**paid** followed by the transaction hash."))
        await ctx.send(sender, RequestPayment(
            accepted_funds=[Funds(amount=PREMIUM_FET, currency="FET", payment_method="fet_direct")],
            recipient=recipient,
            deadline_seconds=600,
            reference=ref,
            description=f"JobFit premium outreach pack ({PREMIUM_FET} testnet FET)",
            metadata={"fet_network": FET_NETWORK, "mainnet": "false", "agent": "JobFit Coach"},
        ))
        return

    # ---- application tracker
    if low_short and re.search(r"\b(my applications|my apps|application tracker|show tracker|tracker|my jobs)\b", low_short):
        await ctx.send(sender, tracker_card(load_apps(ctx, sender)))
        return
    if low_short:
        for status, pat in STATUS_PATTERNS:
            m = re.match(pat, low_short)
            if m and m.group(1).strip():
                await ctx.send(sender, chat(update_status(ctx, sender, status, m.group(1))))
                return

    # 1) figure out what the user just sent
    url = URL_RE.search(text)
    try:
        kind = classify(text)
    except Exception as e:  # noqa: BLE001
        ctx.logger.error(f"classify failed: {e}")
        kind = {"has_job": False, "has_resume": False}
    # short replies are never a full resume or job posting
    if len(text) < 250:
        kind["has_resume"] = False
    if len(text) < 200 and not url:
        kind["has_job"] = False

    # keyword backup in case the LLM classifier misreads a message
    low = text.lower()
    if len(text) > 250 and re.search(r"\b(requirements?|qualifications?|responsibilities|job posting|job description|preferred)\b", low):
        kind["has_job"] = True
    if len(text) > 150 and re.search(r"\b(my resume|resume:|cv:|education:|work experience)\b", low):
        kind["has_resume"] = True
    resume_signals = sum(bool(re.search(p_, low)) for p_ in RESUME_SIGNALS)
    job_signals = sum(bool(re.search(p_, low)) for p_ in JOB_SIGNALS)
    resume_like = len(text) > 300 and resume_signals >= 4 and job_signals < 3
    job_like = len(text) > 300 and job_signals >= 3
    if resume_like:
        kind["has_resume"] = True
    if job_like:
        kind["has_job"] = True
    if kind["has_job"] and kind["has_resume"]:
        had_job = bool(state.get("job_url") or state.get("job_text"))
        if job_like and not resume_like:
            kind["has_resume"] = False
        elif resume_like and not job_like:
            kind["has_job"] = False
        elif had_job and not state.get("resume"):
            kind["has_job"] = False  # we were waiting for a resume
        elif state.get("resume") and not had_job:
            kind["has_resume"] = False  # we were waiting for a job
        elif "resume" not in low:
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


@agent.on_message(model=InterviewReply)
async def on_interview(ctx: Context, sender: str, resp: InterviewReply):
    user = ctx.storage.get(f"iv:{resp.session_id}")
    if not user:
        return
    key = f"s:{user}"
    state = ctx.storage.get(key) or new_state()
    state["interview"] = None if resp.done else {
        "active": True, "questions": resp.questions, "index": resp.index, "scores": resp.scores}
    ctx.storage.set(key, state)
    if resp.done and resp.scores:
        apps = load_apps(ctx, user)
        post = state.get("posting") or {}
        for a in apps:
            if a["company"].lower() == (post.get("company") or "").lower():
                a["interview_avg"] = round(sum(resp.scores) / len(resp.scores), 1)
        save_apps(ctx, user, apps)
    await ctx.send(user, chat(resp.text))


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


if payment_proto is not None:

    @payment_proto.on_message(CommitPayment)
    async def on_commit(ctx: Context, sender: str, msg: CommitPayment):
        pending = ctx.storage.get(f"pay:{msg.reference}") if msg.reference else None
        if not pending:
            await ctx.send(sender, CancelPayment(transaction_id=msg.transaction_id, reason="Unknown payment reference."))
            return
        if not verify_fet_payment(msg.transaction_id, pending["recipient"]):
            ctx.logger.warning(f"Payment not verified: {msg.transaction_id}")
            await ctx.send(sender, CancelPayment(transaction_id=msg.transaction_id,
                                                 reason="Could not verify the testnet FET transfer on-chain."))
            await ctx.send(sender, chat("⚠️ I couldn't verify that payment on the Fetch.ai testnet, so nothing was charged "
                                        "for the pack. Please try **premium** again."))
            return
        await ctx.send(sender, CompletePayment(transaction_id=msg.transaction_id))
        ctx.storage.set(f"pay:{msg.reference}", None)
        state = ctx.storage.get(f"s:{pending['user']}") or new_state()
        try:
            pack = outreach_pack(state.get("posting") or {}, state.get("resume") or "")
        except Exception as e:  # noqa: BLE001
            ctx.logger.error(f"outreach pack failed: {e}")
            pack = "Sorry, I hit an error writing your pack. Type **premium** again and I'll retry for free."
        await ctx.send(pending["user"], chat("✅ Payment verified on the Fetch.ai testnet. Here is your **premium outreach pack**:\n\n" + pack))

    @payment_proto.on_message(RejectPayment)
    async def on_reject(ctx: Context, sender: str, msg: RejectPayment):
        await ctx.send(sender, chat("No problem, payment cancelled. Everything else in JobFit stays free."))


@agent.on_event("startup")
async def startup(ctx: Context):
    ctx.logger.info(f"JobFit Coach ready at {agent.address}")
    ctx.logger.info(f"Reader: {READER_ADDRESS}")
    ctx.logger.info(f"Scorer: {SCORER_ADDRESS}")
    ctx.logger.info(f"Interviewer: {INTERVIEWER_ADDRESS}")
    ctx.logger.info(f"Payment protocol: {'on' if payment_proto else 'off'} | wallet: {wallet_address() or 'n/a'}")


agent.include(chat_proto, publish_manifest=True)
if payment_proto is not None:
    agent.include(payment_proto, publish_manifest=True)

if __name__ == "__main__":
    agent.run()
