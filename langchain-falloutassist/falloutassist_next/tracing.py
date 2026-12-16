"""Create Langfuse callbacks from the administrator's saved configuration."""

from __future__ import annotations

from .config import config_value


def client():
    """A Langfuse client from the saved connection settings."""
    from langfuse import Langfuse

    public = config_value("LANGFUSE_PUBLIC_KEY")
    secret = config_value("LANGFUSE_SECRET_KEY")
    if not public or not secret:
        raise RuntimeError("Langfuse keys are incomplete")
    return Langfuse(public_key=public, secret_key=secret,
                    base_url=config_value("LANGFUSE_BASE_URL") or None)


def callback_handler():
    from langfuse.langchain import CallbackHandler

    client()
    return CallbackHandler(public_key=config_value("LANGFUSE_PUBLIC_KEY"))
