"""Posting Reader agent: turns a job link or pasted posting into structured requirements."""

from uagents import Agent, Context

from shared import READER_SEED, ReadRequest, ReadResponse, read_posting

agent = Agent(
    name="jobfit_posting_reader",
    seed=READER_SEED,
    port=8002,
    mailbox=True,
    publish_agent_details=True,
)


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
