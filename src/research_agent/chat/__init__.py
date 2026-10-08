"""Topic-scoped research chat over a completed run.

Deliberately off the pipeline graph. The chat feature reads the run's *stored*
outputs (selected papers' ``paper_chunks`` + ``paper_insights``) and talks to a
separate provider chain with its own token bucket and failure handling. It
must never import the pipeline's router state, must never set
``llm_degraded``, and must never touch the Groq token bucket or
``llm_call_log`` — a user's question burns chat quota and chat latency only.
"""

from research_agent.chat.client import ChatCallResult, chat_completion
from research_agent.chat.service import ChatService, create_chat_service

__all__ = ["ChatCallResult", "ChatService", "chat_completion", "create_chat_service"]