"""Session-mode skills with a preload list: several skills and single files per call.

`state.<preload_from>` may be a `str` or a `list[str]`. Entry `"<skill>"` preloads that
skill's SKILL.md. Entry `"<skill>/<rel/path>"` preloads one text file from the skill
folder, wrapped as `<skill_resource ...>`. The list can change on every invoke.

Run:  python examples/skills/session_preload_list.py
"""

import asyncio
from pathlib import Path

from dotenv import load_dotenv

from tenxgraph.core.skills import SkillConfig
from tenxgraph.core.state import AgentState, Message
from tenxgraph.prebuilt.agent import ReactAgent
from tenxgraph.storage.checkpointer import InMemoryCheckpointer


load_dotenv()


class DevState(AgentState):
    # Skills and files to preload. Set this list on the server (from auth or tenant),
    # never from raw client input, or users could pull in skills they should not see.
    SKILLS: list[str] = []


agent = ReactAgent(
    model="claude-sonnet-5-5",
    state=DevState(),
    system_prompt=[{"role": "system", "content": "You are a pragmatic engineering assistant."}],
    skills=SkillConfig(
        skills_dir=str(Path(__file__).parent / "dev_skills"),
        mode="session",
        preload_from="SKILLS",  # reads state.SKILLS on every call
    ),
)


async def ask(app, thread_id: str, skills: list[str], text: str) -> None:
    result = await app.ainvoke(
        {"messages": [Message.text_message(text)], "state": {"SKILLS": skills}},
        {"thread_id": thread_id},
    )
    print(f"preloaded: {skills}")
    print(f"user: {text}")
    print("assistant:", result["messages"][-1].text(), "\n")


async def main() -> None:
    app = agent.compile(checkpointer=InMemoryCheckpointer())
    thread = "dev-1"
    await ask(
        app,
        thread,
        ["software-engineering", "software-engineering/subdomains/backend.md", "code-review"],
        "Design a rate limiter for our public API.",
    )
    # Same thread, different list: now the frontend file instead of backend and review.
    await ask(
        app,
        thread,
        ["software-engineering", "software-engineering/subdomains/frontend.md"],
        "What should the UI do when a user hits that limit?",
    )
    await app.aclose()


if __name__ == "__main__":
    asyncio.run(main())
