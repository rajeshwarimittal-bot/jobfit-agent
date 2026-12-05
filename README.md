![JobFit](assets/jobfit-banner.png)

# JobFit: a multi-agent job application coach

![tag:innovationlab](https://img.shields.io/badge/innovationlab-3D8BD3)
![tag:hackathon](https://img.shields.io/badge/hackathon-5F43F1)

Built for **SJSU Fetch-a-thon 2026** (The Personal Agent Hackathon).

## The problem
Students send dozens of applications with one generic resume. Tailoring a resume to each posting takes 30–60 minutes, so most people skip it, and applicant tracking systems filter them out before a human ever reads their resume.

## Why someone would hire JobFit
JobFit tailors an application in about a minute, entirely inside an ASI:One chat. Paste a job link and your resume, and a team of four agents:
- reads the posting and pulls out the **required and preferred skills**
- computes a **fit score** with a deterministic matcher, so the number is not made up by the LLM
- computes an **ATS score**, which shows how an applicant tracking system would read the resume: exact keyword match (60%) plus format checks (40%) for contact info, standard headings, numbers that show results, action verbs, length, and no "I/my"
- lists the **exact keywords to add word for word** and gives a **ready-to-paste Skills line**
- reply **"ATS resume"** to get a full ATS-friendly, single-column, plain-text resume (it writes [add number] instead of inventing figures)
- shows the skills you **match** and the **gaps**, with a quick way to close each gap
- rewrites your **real** experience into tailored resume bullets (it never invents experience)
- drafts a **cover note** and gives you **5 likely interview questions** with tips
- writes **two LinkedIn connection notes** (one to a recruiter, one to someone already in the role) and adds **one-click LinkedIn search links** for recruiters, people in that role, and alumni from your school at the company. These are search links, not scraping: you open them while signed in to LinkedIn
- runs a **mock interview** (4th agent): type **"practice interview"** and the Interview Coach asks 5 questions written for that exact role and your resume, one at a time, scores each answer 1–10 with the STAR method (Situation, Task, Action, Result), shows what was strong and what was missing, gives a stronger version of your answer, and ends with an average score, a readiness level, and 3 things to practice
- keeps an **application tracker**: every job you analyze is saved automatically with its fit and ATS scores. Type **"my applications"** to see the table, and update it in plain words: "applied to Acme", "got an interview at Acme", "got an offer from Acme", "rejected by Acme". It nudges you to apply when the fit is 60+ and reminds you to follow up 7 days after applying
- uses **ASI:One interactive cards**: after the report, a card with your scores and one-tap buttons (Practice interview, ATS-friendly resume, My applications, Premium outreach pack); the tracker is a carousel where you tap **Mark as applied / Got an interview / Got an offer**
- implements the **Agent Payment Protocol** (seller role): type **premium** and the Coach sends a `RequestPayment` for a recruiter outreach pack (cold email, LinkedIn note, follow-ups, thank-you note, 2-week schedule), priced at 0.5 **testnet** FET (no real money). On `CommitPayment` it verifies the transfer on the Fetch.ai testnet ledger, then sends `CompletePayment` and the pack. If your client shows no pay button, send the testnet FET and reply `paid <tx hash>`
- answers **follow-up questions**, such as "make bullet 2 shorter" or "how do I explain the SQL gap?"

## Architecture
![How JobFit works](assets/jobfit-architecture.png)

```
 User (ASI:One chat)
        │  Agent Chat Protocol
        ▼
 ┌──────────────┐  ReadRequest   ┌─────────────────┐
 │ JobFit Coach │ ─────────────▶ │ Posting Reader  │  fetches the job page and extracts
 │ (orchestrator│ ◀───────────── │                 │  requirements with ASI:One LLM
 │  + writer)   │  ReadResponse  └─────────────────┘
 │              │  ScoreRequest  ┌─────────────────┐
 │              │ ─────────────▶ │  Fit Scorer     │  deterministic fit score (synonyms, stems)
 │              │ ◀───────────── │                 │  + ATS score (exact keywords + format checks)
 │              │  ScoreResponse └─────────────────┘
 │  tracker in  │  InterviewReq  ┌─────────────────┐
 │  agent       │ ─────────────▶ │ Interview Coach │  role-specific questions, STAR scoring,
 │  storage     │ ◀───────────── │                 │  stronger sample answers, readiness summary
 └──────────────┘  InterviewReply└─────────────────┘
```
**Error handling:** if a specialist agent doesn't answer within 75 seconds, the Coach finishes the job itself, so the user never gets stuck. Bad links and empty postings get clear messages that tell the user what to do.

## Agents
| Agent | Role | Address | Agentverse profile |
|---|---|---|---|
| JobFit Coach | Chat with users, orchestrate, write report | `agent1qvt4lv7aw7jsgycvsmaedhpsdvhws7ewfqj22wl924qlgt3jg3uuc4kz5w0` | [Profile](https://agentverse.ai/agents/details/agent1qvt4lv7aw7jsgycvsmaedhpsdvhws7ewfqj22wl924qlgt3jg3uuc4kz5w0/profile) |
| JobFit Posting Reader | Extract job requirements | `agent1qvqpyr9tm3vylgz2mjn723afju9lwzgcu5uzntwwup94dk3tzsunv49p4qf` | [Profile](https://agentverse.ai/agents/details/agent1qvqpyr9tm3vylgz2mjn723afju9lwzgcu5uzntwwup94dk3tzsunv49p4qf/profile) |
| JobFit Fit Scorer | Score resume vs. requirements | `agent1q2e8cfspg2reqjpdcd6ute673htr3uqwvhyu96rlx96z5dwz8nru5lm6r4e` | [Profile](https://agentverse.ai/agents/details/agent1q2e8cfspg2reqjpdcd6ute673htr3uqwvhyu96rlx96z5dwz8nru5lm6r4e/profile) |
| JobFit Interview Coach | Mock interview with STAR scoring | `agent1qvkg9ck0pe6uf02pmy6z96gv2r9gl9jun4mlwzspu40p8xnvketq785wljz` | [Profile](https://agentverse.ai/agents/details/agent1qvkg9ck0pe6uf02pmy6z96gv2r9gl9jun4mlwzspu40p8xnvketq785wljz/profile) |

**Live deployment:** all four agents run as **Agentverse hosted agents**, so they're always on with no laptop needed. The deployed code is in [`agentverse/`](agentverse/). The root `*_agent.py` files are an earlier local (mailbox) version of the first three agents.

## Tech
uAgents · Agent Chat Protocol · Agentverse (mailbox agents) · ASI:One LLM (`asi1`) · Python

## Run it
**Easiest:** just chat with **JobFit Coach** in ASI:One. It's already live.

**Deploy your own copy on Agentverse:** create 4 blank hosted agents, paste in the 4 files from `agentverse/`, add the secret `ASI_ONE_API_KEY` to the Coach, the Reader and the Interview Coach, put the Reader, Scorer and Interviewer addresses at the top of `coach_hosted.py`, then start all four.

**Run locally instead (mailbox agents):**
```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp env.example .env              # add your ASI:One API key and 3 different seed phrases
```
Open **3 terminals** (activate the venv in each one) and run:
```bash
python reader_agent.py
python scorer_agent.py
python coach_agent.py
```
For **each** agent: open the **Agent Inspector** link printed in its terminal, click **Connect**, then choose **Mailbox**. Then open the Coach's **Agent Profile** on Agentverse and click **Chat with Agent**.

## Try it in ASI:One
1. Paste a job posting link, or the job description text.
2. Paste your resume text.
3. Get your fit report, then ask follow-ups.
4. Type `practice interview` for a scored mock interview (`stop interview` to end it).
5. Type `my applications` to see your tracker, and tell it `applied to <company>` when you apply.

Type `reset` anytime to start over.

## Demo video
[Watch the 4-minute demo](https://drive.google.com/file/d/1Np9rleCON3ITqiNbpQv8ei_UzjfC_a6j/view) · [Shared ASI:One chat](https://asi1.ai/shared-chat/8dc0d975-2796-4199-baba-c25479030434)
