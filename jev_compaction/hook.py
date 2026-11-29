"""Claude Code `session.compact` adapter: stdin JSON -> stdout JSON. Standard library only.

Input (from plugin/hooks/jev.ts): {"trigger": str, "cwd": str, "mode": "classic" | "budget",
                                  "messages": [SessionMessage, ...], ...}
Output, one JSON object:
    {"messages": [SessionMessage, ...], "stats": {...}}   compaction to apply
    {"fallback": "<reason>"}                              caller must run the built-in compaction

SessionMessage = {role, text, toolUses: [{tool_use_id, tool, input, result?, text?, isError?}],
                  toolResults?: [{tool_use_id, text, isError, result?}], handle?}

A message whose content the core left unchanged is returned as the original object, handle
included, so the engine keeps it verbatim. Anything the core changed or merged is rebuilt from its
fields and carries no handle. Nothing here ever raises past `main`, prints a key, or logs message
text.
"""
from __future__ import annotations

import dataclasses
import fnmatch
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO

from . import jev
from .core import DEFAULT_VALUE_PATTERNS, Ask, Config, compact, redact_secrets

OFF_SWITCH_NAME = "jev-compaction.off"
DEFAULT_LOG = Path(__file__).resolve().parent.parent / "logs" / "decisions.jsonl"
DEFAULT_PINS = Path(__file__).resolve().parent.parent / "pins.json"
REASON_MAX_CHARS = 200
GIT_TIMEOUT_S = 5


def default_off_path() -> Path:
    home = os.environ.get("USERPROFILE") or os.environ.get("HOME") or str(Path.home())
    return Path(home) / ".claude" / OFF_SWITCH_NAME


def _scrub(text: str) -> str:
    """Short single-line reason with the Jev key and any credential-shaped value blanked out."""
    route = jev._route()
    secrets = [os.environ.get(variable, "") for variable, _, _ in jev.ROUTES]
    for secret in secrets + ([route[0]] if route else []):
        if len(secret) >= 8:
            text = text.replace(secret, "[redacted]")
    text = " ".join(redact_secrets(text).split())
    return text if len(text) <= REASON_MAX_CHARS else text[:REASON_MAX_CHARS] + "..."


def _fail_reason(exc: BaseException) -> str:
    return _scrub(f"{type(exc).__name__}: {exc}")


# ---- SessionMessage <-> Anthropic messages ----------------------------------------------------

def to_api(message: dict[str, Any]) -> dict[str, Any]:
    """One SessionMessage as an Anthropic message. Content is always a block list."""
    role = message["role"]
    if role not in ("user", "assistant"):
        raise ValueError(f"unexpected role {role!r}")
    text = message.get("text") or ""
    blocks: list[dict[str, Any]] = []
    for result in message.get("toolResults") or []:
        block = {"type": "tool_result", "tool_use_id": result["tool_use_id"],
                 "content": result.get("text") or ""}
        if result.get("isError"):
            block["is_error"] = True
        blocks.append(block)
    if text:
        blocks.append({"type": "text", "text": text})
    for use in message.get("toolUses") or []:
        blocks.append({"type": "tool_use", "id": use["tool_use_id"], "name": use["tool"],
                       "input": use.get("input") or {}})
    return {"role": role, "content": blocks}


def _without_result(entry: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in entry.items() if k != "result"}


def _rebuild_session_message(api: dict[str, Any], uses: dict[str, dict[str, Any]],
                             results: dict[str, dict[str, Any]],
                             trimmed: frozenset[str] = frozenset()) -> dict[str, Any]:
    """A changed or merged message, built from its fields; never carries a handle."""
    content = api["content"]
    if isinstance(content, str):
        content = [{"type": "text", "text": content}]
    texts, tool_uses, tool_results = [], [], []
    for block in content:
        kind = block.get("type")
        if kind == "text":
            texts.append(block["text"])
        elif kind == "tool_use":
            original = uses.get(block["id"])
            if original is None:
                original = {"tool_use_id": block["id"], "tool": block["name"], "input": block["input"]}
            elif (original.get("input") or {}) != block["input"]:
                # Input trimmed (written content): the result/text copies would carry it back in.
                original = {**{k: v for k, v in original.items() if k not in ("result", "text")},
                            "input": block["input"]}
            tool_uses.append(original)
        elif kind == "tool_result":
            text = block["content"] if isinstance(block["content"], str) else ""
            original = results.get(block["tool_use_id"])
            if original is not None and (original.get("text") or "") == text:
                # unchanged result: the engine's own summary (minus the structured copy of a
                # call whose written content was trimmed)
                tool_results.append(_without_result(original) if block["tool_use_id"] in trimmed else original)
            else:
                tool_results.append({"tool_use_id": block["tool_use_id"], "text": text,
                                     "isError": bool(block.get("is_error", False))})
    message: dict[str, Any] = {"role": api["role"], "text": "\n".join(texts),
                               "toolUses": tool_uses}
    if tool_results:
        message["toolResults"] = tool_results
    return message


def to_session(originals: list[dict[str, Any]], api_originals: list[dict[str, Any]],
               output: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Map the core's output back. The core keeps order, so each output message is matched, in
    order, to the next original whose converted content is identical; that original (handle and
    all) is returned as is. Everything else is rebuilt without a handle."""
    uses = {u["tool_use_id"]: u for m in originals for u in m.get("toolUses") or []}
    results = {r["tool_use_id"]: r for m in originals for r in m.get("toolResults") or []}
    trimmed = frozenset(  # calls whose written content the core trimmed out of the input
        block["id"] for api in output if isinstance(api["content"], list) for block in api["content"]
        if block.get("type") == "tool_use" and block["id"] in uses
        and (uses[block["id"]].get("input") or {}) != block["input"])
    session, cursor = [], 0
    for api in output:
        match = next((i for i in range(cursor, len(originals)) if api_originals[i] == api), None)
        if match is None:
            session.append(_rebuild_session_message(api, uses, results, trimmed))
        else:
            message = originals[match]
            if message.get("toolResults") or message.get("toolUses"):
                # A handle-kept tool row is written back with its OLD links: a tool_result row keeps
                # `sourceToolAssistantUUID` and is parented on the old assistant row, and a kept
                # assistant row shares its API message id with the pre-compaction row, so a resumed
                # session walks into the old history and doubles tool_use ids (calibration/work/e2e2,
                # the desktop trial). Built from its fields the row is chained on the new rows.
                # So a message with tool blocks never keeps its handle.
                message = {**{k: v for k, v in message.items() if k != "handle"},
                           "toolResults": [_without_result(r) if r["tool_use_id"] in trimmed else r
                                           for r in message.get("toolResults") or []]}
                if not message["toolResults"]:
                    del message["toolResults"]
            session.append(message)
            cursor = match + 1
    return session


# ---- per-project pin profiles ------------------------------------------------------------------

def _norm(path: str) -> str:
    return path.replace("\\", "/").rstrip("/").lower()


def _profile_matches(cwd: str, roots: list[str]) -> bool:
    here = _norm(cwd)
    for root in roots:
        root = _norm(root)
        if fnmatch.fnmatchcase(here, root) or fnmatch.fnmatchcase(here, root + "/*"):
            return True
    return False


def _string_list(profile: dict[str, Any], key: str) -> list[str]:
    value = profile.get(key, [])
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"profile key {key!r} must be a list of strings")
    return value


def _pins_file_globs(cwd: str) -> list[str]:
    """Globs from <git common dir>/info/jev-pins. Any error means no extra pins."""
    try:
        done = subprocess.run(["git", "rev-parse", "--git-common-dir"], cwd=cwd, capture_output=True,
                              text=True, timeout=GIT_TIMEOUT_S, check=True)
        common = Path(done.stdout.strip())
        if not common.is_absolute():
            common = Path(cwd) / common
        lines = (common / "info" / "jev-pins").read_text(encoding="utf-8").splitlines()
        return [line.strip() for line in lines if line.strip() and not line.strip().startswith("#")]
    except Exception:  # noqa: BLE001 - no repo, no git, no file: no extra pins
        return []


def load_config(cwd: Any, pins_path: Path | None = None) -> tuple[Config, dict[str, Any], list[str]]:
    """(config, meta, warnings) for a session cwd. Never raises.

    meta = {"profile": name | None, "pins_file_globs": int}. A missing cwd, an unreadable or invalid
    pins.json, or no profile whose roots cover cwd all give the default Config(); only the invalid
    file adds a warning. The first matching profile wins.
    """
    meta: dict[str, Any] = {"profile": None, "pins_file_globs": 0}
    if not isinstance(cwd, str) or not cwd:
        return Config(), meta, []
    path = pins_path if pins_path is not None else DEFAULT_PINS
    try:
        if not path.exists():
            return Config(), meta, []
        data = json.loads(path.read_text(encoding="utf-8"))
        profiles = data["profiles"]
        if not isinstance(profiles, list):
            raise ValueError("profiles must be a list")
        for profile in profiles:
            roots = _string_list(profile, "roots")
            if not _profile_matches(cwd, roots):
                continue
            pin_paths = _string_list(profile, "pin_paths")
            unpin_paths = _string_list(profile, "unpin_paths")
            patterns = _string_list(profile, "pin_patterns")
            for pattern in patterns:
                re.compile(pattern)
            extra = _pins_file_globs(cwd) if profile.get("pins_file") is True else []
            meta = {"profile": str(profile.get("name")), "pins_file_globs": len(extra)}
            moved = tuple((str(pair[0]), str(pair[1])) for pair in profile.get("moved_dirs") or []
                          if isinstance(pair, (list, tuple)) and len(pair) == 2)
            return Config(pin_paths=tuple(pin_paths) + tuple(extra), unpin_paths=tuple(unpin_paths),
                          pin_patterns=DEFAULT_VALUE_PATTERNS + tuple(patterns),
                          inbound_message_globs=tuple(_string_list(profile, "inbound_message_globs")),
                          moved_dirs=moved), meta, []
        return Config(), meta, []
    except Exception as exc:  # noqa: BLE001 - bad config must not break or change compaction
        return Config(), {"profile": None, "pins_file_globs": 0}, [
            _scrub(f"pins.json ignored ({type(exc).__name__}: {exc})")]


# ---- run ---------------------------------------------------------------------------------------

def _log(log_path: Path, entry: dict[str, Any]) -> None:
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:  # noqa: BLE001 - logging must never break a compaction
        pass


def run(raw: str, *, ask: Ask | None = None, config: Config | None = None,
        off_path: Path | None = None, log_path: Path | None = None,
        pins_path: Path | None = None) -> dict[str, Any]:
    """The whole adapter over one stdin payload. Always returns a dict; never raises.

    `config` given: used as is unless the event includes `mode`. Otherwise the config is chosen by
    the event's `cwd` from pins.json and its mode defaults to `classic`.
    """
    ask = ask or jev.ask
    log_path = log_path if log_path is not None else DEFAULT_LOG
    trigger = None
    meta: dict[str, Any] = {}
    try:
        if (off_path if off_path is not None else default_off_path()).exists():
            return {"fallback": "off switch"}
        event = json.loads(raw)
        if not isinstance(event, dict):
            raise ValueError("event is not an object")
        trigger = event.get("trigger")
        mode = event.get("mode", "classic")
        if mode not in ("classic", "budget"):
            raise ValueError("mode must be 'classic' or 'budget'")
        originals = event.get("messages")
        if not isinstance(originals, list) or not originals:
            raise ValueError("no messages")
        api_originals = [to_api(m) for m in originals]
        if config is None:
            config, meta, warnings = load_config(event.get("cwd"), pins_path)
            config = dataclasses.replace(config, mode=mode)
            for warning in warnings:
                _log(log_path, {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                "trigger": trigger, "status": "warning", "reason": warning})
        elif "mode" in event:
            config = dataclasses.replace(config, mode=mode)
        session_cwd = event.get("cwd")
        if config.cwd is None and isinstance(session_cwd, str) and session_cwd:
            config = dataclasses.replace(config, cwd=session_cwd)  # written content is trimmed only inside it
        result = compact(api_originals, config, ask)
        messages = to_session(originals, api_originals, result.messages)
        stats = dict(result.stats, messages_before=len(originals), messages_after=len(messages))
        _log(log_path, {
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "trigger": trigger, "status": "compacted", **meta, "stats": stats,
            "decisions": [{"call_id": d.call_id, "tool": d.tool, "action": d.action,
                           "reason": _scrub(d.reason), "call_p": d.call_p, "result_p": d.result_p,
                           **({"category": d.category} if d.category is not None else {})}
                          for d in result.decisions]})
        return {"messages": messages, "stats": stats}
    except Exception as exc:  # noqa: BLE001 - every failure means "use the built-in summary"
        reason = _fail_reason(exc)
        _log(log_path, {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        "trigger": trigger if isinstance(trigger, str) else None,
                        "status": "fallback", **meta, "reason": reason})
        return {"fallback": reason}


def main(stdin: TextIO | None = None, stdout: TextIO | None = None, **kwargs: Any) -> int:
    try:
        raw = (stdin or sys.stdin).read()
    except Exception as exc:  # noqa: BLE001
        out = {"fallback": _fail_reason(exc)}
    else:
        out = run(raw, **kwargs)
    (stdout or sys.stdout).write(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    # The parent reads stdout as UTF-8 JSON; Windows would otherwise use the console code page.
    for stream in (sys.stdin, sys.stdout):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
        except Exception:  # noqa: BLE001
            pass
    sys.exit(main())
