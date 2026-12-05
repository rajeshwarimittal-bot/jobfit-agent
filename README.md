![JobFit](assets/jobfit-banner.png)

# JobFit: a multi-agent job application coach

![tag:innovationlab](https://img.shields.io/badge/innovationlab-3D8BD3)
![tag:hackathon](https://img.shields.io/badge/hackathon-5F43F1)

Built for **SJSU Fetch-a-thon 2026** (The Personal Agent Hackathon).

## The problem
Students send dozens of applications with one generic resume. Tailoring a resume to each posting takes 30–60 minutes, so most people skip it, and applicant tracking systems filter them out before a human ever reads their resume.

## Why someone would hire JobFit
JobFit tailors an application in about a minute, entirely inside an ASI:One chat. Paste a job link and your resume, and a team of three agents:
- reads the posting and pulls out the **required and preferred skills**
- computes a **fit score** with a deterministic matcher, so the number is not made up by the LLM
- computes an **ATS score**, which shows how an applicant tracking system would read the resume: exact keyword match (60%) plus format checks (40%) for contact info, standard headings, numbers that show results, action verbs, length, and no "I/my"
- lists the **exact keywords to add word for word** and gives a **ready-to-paste Skills line**
- reply **"ATS resume"** to get a full ATS-friendly, single-column, plain-text resume (it writes [add number] instead of inventing figures)
- shows the skills you **match** and the **gaps**, with a quick way to close each gap
- rewrites your **real** experience into tailored resume bullets (it never invents experience)
- drafts a **cover note** and gives you **5 likely interview questions** with tips
- writes **two LinkedIn connection notes** (one to a recruiter, one to someone already in the role) and adds **one-click LinkedIn search links** for recruiters, people in that role, and alumni from your school at the company. These are search links, not scraping: you open them while signed in to LinkedIn
- answers **follow-up questions**, such as "make bullet 2 shorter" or "how do I explain the SQL gap?"

## Architecture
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
 └──────────────┘  ScoreResponse └─────────────────┘
```
**Error handling:** if a specialist agent doesn't answer within 75 seconds, the Coach finishes the job itself, so the user never gets stuck. Bad links and empty postings get clear messages that tell the user what to do.

## Agents
| Agent | Role | Address | Agentverse profile |
|---|---|---|---|
| JobFit Coach | Chat with users, orchestrate, write report | `agent1qvt4lv7aw7jsgycvsmaedhpsdvhws7ewfqj22wl924qlgt3jg3uuc4kz5w0` | [Profile](https://agentverse.ai/agents/details/agent1qvt4lv7aw7jsgycvsmaedhpsdvhws7ewfqj22wl924qlgt3jg3uuc4kz5w0/profile) |
| JobFit Posting Reader | Extract job requirements | `agent1qvqpyr9tm3vylgz2mjn723afju9lwzgcu5uzntwwup94dk3tzsunv49p4qf` | [Profile](https://agentverse.ai/agents/details/agent1qvqpyr9tm3vylgz2mjn723afju9lwzgcu5uzntwwup94dk3tzsunv49p4qf/profile) |
| JobFit Fit Scorer | Score resume vs. requirements | `agent1q2e8cfspg2reqjpdcd6ute673htr3uqwvhyu96rlx96z5dwz8nru5lm6r4e` | [Profile](https://agentverse.ai/agents/details/agent1q2e8cfspg2reqjpdcd6ute673htr3uqwvhyu96rlx96z5dwz8nru5lm6r4e/profile) |

**Live deployment:** all three agents run as **Agentverse hosted agents**, so they're always on with no laptop needed. The deployed code is in [`agentverse/`](agentverse/). The root `*_agent.py` files are the same system as local mailbox agents.

## Tech
uAgents · Agent Chat Protocol · Agentverse (mailbox agents) · ASI:One LLM (`asi1`) · Python

## Run it
**Easiest:** just chat with **JobFit Coach** in ASI:One. It's already live.

**Deploy your own copy on Agentverse:** create 3 blank hosted agents, paste in the 3 files from `agentverse/`, add the secret `ASI_ONE_API_KEY` to the Coach and the Reader, put the Reader and Scorer addresses at the top of `coach_hosted.py`, then start all three.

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
3. Get your fit report, then ask follow-ups. Type `reset` to start over.

## Demo video
PASTE_VIDEO_LINK
