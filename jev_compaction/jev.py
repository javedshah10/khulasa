"""Jev client: the `ask` callable that core.score_calls expects. Standard library only.

Two routes use the same wire format (model, JSON-string state, typed questions -> {"answers": {...}}):
TypeSafe when TYPESAFE_API_KEY is set, otherwise OpenRouter. The key is read from the environment
on each call and never printed, logged or returned.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

ROUTES = (  # (key variable, URL, model), first key present wins
    ("TYPESAFE_API_KEY", "https://api.typesafe.ai/v1/systemone", "jev-latest"),
    ("OPENROUTER_API_KEY", "https://openrouter.ai/api/alpha/decisions", "typesafe/jev-1.13"),
)
OPENROUTER_KEY_FILE = os.path.join("~", ".codex", "openrouter_key")
"""Optional key-file route keeps the key out of settings.json. Strip a trailing newline before
building the Bearer header so it cannot leak into the request."""


def _route() -> tuple[str, str, str] | None:
    for name, url, model in ROUTES:
        if os.environ.get(name):
            return os.environ[name].strip(), url, model
    try:
        with open(os.path.expanduser(OPENROUTER_KEY_FILE), encoding="utf-8") as file:
            key = file.read().strip()
    except OSError:
        return None
    return (key, *ROUTES[1][1:]) if key else None


class JevError(RuntimeError):
    """Upstream status and body, so a wrong wire format is visible rather than guessed."""


def ask(state: Any, questions: dict[str, dict[str, Any]], *,
        model: str | None = None, timeout: float = 30.0) -> dict[str, Any]:
    route = _route()
    if route is None:
        raise JevError(f"neither {' nor '.join(k for k, _, _ in ROUTES)} is set, "
                       f"and {OPENROUTER_KEY_FILE} is missing or empty")
    key, url, default_model = route
    payload = {
        "model": model or default_model,
        "state": state if isinstance(state, str) else json.dumps(state, ensure_ascii=False),
        "questions": questions,
    }
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), method="POST",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - fixed https URL
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        body = err.read().decode("utf-8", errors="replace")[:1500]
        raise JevError(f"HTTP {err.code} from {url}: {body}") from None
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as err:
        raise JevError(f"{type(err).__name__} calling {url}: {err}") from None
