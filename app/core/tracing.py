"""Langfuse tracing: a LangChain callback handler wired into every graph invocation.

Unlike LangSmith's passive env-var auto-instrumentation, Langfuse's LangChain
integration requires an explicit `CallbackHandler` passed via
`config={"callbacks": [...]}` on each invocation (see `app.main._thread_config`).

The Langfuse v3 SDK's `get_client()`/`CallbackHandler()` read credentials
exclusively from `LANGFUSE_PUBLIC_KEY`/`LANGFUSE_SECRET_KEY`/`LANGFUSE_BASE_URL`
in `os.environ` - so when a secret came from Azure Key Vault (not the process
environment), it's mirrored into `os.environ` here before the client is built.
"""

from __future__ import annotations

import os

from langchain_core.callbacks import BaseCallbackHandler
from loguru import logger

from app.core.config import get_settings


def build_langfuse_callbacks() -> list[BaseCallbackHandler]:
    """Return a Langfuse `CallbackHandler` list, or an empty list if tracing isn't configured.

    Returns:
        A single-item list with a configured `CallbackHandler`, or `[]` when
        `langfuse_public_key`/`langfuse_secret_key` aren't set (tracing is
        purely optional demo material, never required for the agent to run).
    """
    settings = get_settings()
    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        logger.info("Langfuse keys not configured; tracing disabled")
        return []

    os.environ.setdefault("LANGFUSE_PUBLIC_KEY", settings.langfuse_public_key)
    os.environ.setdefault("LANGFUSE_SECRET_KEY", settings.langfuse_secret_key)
    os.environ.setdefault("LANGFUSE_BASE_URL", settings.langfuse_base_url)

    from langfuse import get_client
    from langfuse.langchain import CallbackHandler

    get_client()  # initializes the process-wide Langfuse client singleton
    return [CallbackHandler()]
