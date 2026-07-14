from collections.abc import Callable

from agentic_rag_deepseek.agent import VerifiedAgentRunResult, run_verified_agent

AgentRunner = Callable[..., VerifiedAgentRunResult]


def get_agent_runner() -> AgentRunner:
    """Return the production verified-agent runner."""

    return run_verified_agent
