"""Wire settings, the LLM, the index, the agents and the graph together."""

from __future__ import annotations

from .agents.base import Agent
from .agents.code import CodeAgent
from .agents.general import GeneralAgent
from .agents.math import MathAgent
from .config import Settings
from .graph import Tutor
from .llm import LLM, OpenAICompatLLM
from .retrieval import BM25Index
from .router import Router
from .schemas import Route


def build_llm(settings: Settings) -> LLM | None:
    return OpenAICompatLLM.from_settings(settings) if settings.llm_configured else None


def build_tutor(settings: Settings, llm: LLM, index: BM25Index | None = None) -> Tutor:
    index = index or BM25Index.from_dir(settings.docs_dir)
    agents: dict[Route, Agent] = {
        "math": MathAgent(
            llm, timeout_s=settings.math_timeout_s, memory_mb=settings.math_memory_mb
        ),
        "code": CodeAgent(
            llm, timeout_s=settings.sandbox_timeout_s, memory_mb=settings.sandbox_memory_mb
        ),
        "general": GeneralAgent(
            llm, index, top_k=settings.retrieval_top_k, min_score=settings.retrieval_min_score
        ),
    }
    router = Router(llm, threshold=settings.router_threshold, mode=settings.router_mode)
    return Tutor(router=router, agents=agents, max_attempts=settings.max_attempts)
