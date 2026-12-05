"""JobFit Fit Scorer - Agentverse hosted agent.
Deterministic skill match between job requirements and a resume."""

import re
from typing import List

from uagents import Agent, Context, Model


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


def has_skill(skill: str, resume: str) -> bool:
    """A skill matches if any of its alternatives ("Tableau or Power BI") matches.
    Text in parentheses is treated as detail, and filler words are ignored."""
    s = skill.lower().replace("a/b", "ab")
    main = s.split("(")[0]
    alts = [a for a in re.split(r"\bor\b|/|,|;", main) if a.strip()] or [main]
    return any(_alt_match(a, resume) for a in alts)


def score_fit(must_have: List[str], nice_to_have: List[str], resume_text: str) -> dict:
    resume = resume_text.lower()
    mm = [s for s in must_have if has_skill(s, resume)]
    mx = [s for s in must_have if s not in mm]
    nm = [s for s in nice_to_have if has_skill(s, resume)]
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


@agent.on_event("startup")
async def startup(ctx: Context):
    ctx.logger.info(f"Fit Scorer ready at {agent.address}")


@agent.on_message(model=ScoreRequest, replies=ScoreResponse)
async def handle_score(ctx: Context, sender: str, req: ScoreRequest):
    ctx.logger.info(f"Scoring session {req.session_id}")
    result = score_fit(req.must_have, req.nice_to_have, req.resume_text)
    result.update(ats_check(req.must_have, req.nice_to_have, req.resume_text))
    ctx.logger.info(f"Score {result['score']} ATS {result['ats_score']} | must: {req.must_have} | missing: {result['must_missing']}")
    await ctx.send(sender, ScoreResponse(session_id=req.session_id, **result))


if __name__ == "__main__":
    agent.run()
