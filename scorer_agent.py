"""Fit Scorer agent: deterministic skill match between requirements and a resume."""

from uagents import Agent, Context

from shared import SCORER_SEED, ScoreRequest, ScoreResponse, ats_check, score_fit

agent = Agent(
    name="jobfit_fit_scorer",
    seed=SCORER_SEED,
    port=8003,
    mailbox=True,
    publish_agent_details=True,
)


@agent.on_event("startup")
async def startup(ctx: Context):
    ctx.logger.info(f"Fit Scorer ready at {agent.address}")


@agent.on_message(model=ScoreRequest, replies=ScoreResponse)
async def handle_score(ctx: Context, sender: str, req: ScoreRequest):
    ctx.logger.info(f"Scoring session {req.session_id}")
    result = score_fit(req.must_have, req.nice_to_have, req.resume_text)
    result.update(ats_check(req.must_have, req.nice_to_have, req.resume_text))
    await ctx.send(sender, ScoreResponse(session_id=req.session_id, **result))


if __name__ == "__main__":
    agent.run()
