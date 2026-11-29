"""Tests for jev_compaction.hook. No network: Jev is replaced by a fake `ask`."""
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from jev_compaction import hook
from jev_compaction.core import Config
from jev_compaction.jev import JevError

FAKE_KEY = "sk-test-0123456789-not-a-real-key"
ROOT = Path(__file__).resolve().parent.parent


def assistant(handle, text, cid=None, **inp):
    uses = []
    if cid:
        uses = [{"tool_use_id": cid, "tool": "Read", "input": inp, "text": "x" * 2000,
                 "result": {"file": {"content": "x" * 2000}}}]
    return {"role": "assistant", "text": text, "toolUses": uses, "handle": handle}


def result(handle, cid, text="x" * 2000):
    return {"role": "user", "text": "", "toolUses": [], "handle": handle,
            "toolResults": [{"tool_use_id": cid, "text": text, "isError": False,
                             "result": {"file": {"content": text}}}]}


def history(n, paths=None):
    """user, then n x (assistant text + Read call, user result), then a closing assistant."""
    paths = paths or {}
    msgs = [{"role": "user", "text": "start", "toolUses": [], "handle": "h_u"}]
    for i in range(n):
        msgs.append(assistant(f"h_a{i}", f"step {i}", f"c{i}",
                              file_path=paths.get(i, f"src/m{i}.py")))
        msgs.append(result(f"h_r{i}", f"c{i}"))
    msgs.append(assistant("h_end", "done"))
    return msgs


def fake_ask(scores, calls=None):
    """scores: {call_id: (call_p, result_p)}; unknown ids score (0, 0)."""
    def ask(state, questions):
        if calls is not None:
            calls.append(set(name.rsplit(":", 1)[0] for name in questions))
        answers = {}
        for name in questions:
            cid, kind = name.rsplit(":", 1)
            pair = scores.get(cid, (0.0, 0.0))
            answers[name] = {"noul": pair[0] if kind == "call" else pair[1]}
        return {"answers": answers}
    return ask


def go(messages, ask, tmp_path, config=None, trigger="manual", cwd=None):
    log = tmp_path / "logs" / "decisions.jsonl"
    out = hook.run(json.dumps({"trigger": trigger, "messages": messages, **({"cwd": cwd} if cwd else {})}),
                   ask=ask, config=config,
                   off_path=tmp_path / "absent.off", log_path=log)
    return out, log


def ids(messages, key, field):
    return {item[field] for m in messages for item in m.get(key) or []}


def has_tool_blocks(m):
    return bool(m.get("toolUses") or m.get("toolResults"))


def nohandle(m):
    return {k: v for k, v in m.items() if k != "handle"}


def test_round_trip_keeps_handles_on_untouched_messages(tmp_path):
    msgs = history(8)
    keep_all = {f"c{i}": (1.0, 1.0) for i in range(8)}
    out, _ = go(msgs, fake_ask(keep_all), tmp_path)
    # same content and original tool summaries; text-only messages keep their handle, messages with
    # tool blocks do not (a kept tool row is re-linked to the OLD history on resume)
    assert out["messages"] == [nohandle(m) if has_tool_blocks(m) else m for m in msgs]
    assert all(("handle" in m) != has_tool_blocks(m) for m in out["messages"])
    assert out["stats"]["chars_before"] == out["stats"]["chars_after"]


def test_dropped_result_loses_handle_and_never_orphans_its_call(tmp_path):
    msgs = history(8)
    scores = {f"c{i}": (1.0, 1.0) for i in range(8)}
    scores["c0"] = (0.0, 0.0)
    out, _ = go(msgs, fake_ask(scores), tmp_path)
    got = out["messages"]
    assert out["stats"]["dropped"] == 1
    # neither half of the dropped call survives, and every other call keeps both halves
    assert "c0" not in ids(got, "toolUses", "tool_use_id") | ids(got, "toolResults", "tool_use_id")
    assert ids(got, "toolUses", "tool_use_id") == ids(got, "toolResults", "tool_use_id") == \
        {f"c{i}" for i in range(1, 8)}
    # the message that held the call is rebuilt (merged with its neighbour): no handle
    merged = next(m for m in got if "step 0" in m["text"])
    assert "handle" not in merged and "step 1" in merged["text"]
    # everything the core did not change keeps its handle and its content
    by_handle = {m["handle"]: m for m in msgs}
    for m in got:
        if "handle" in m:
            assert m == by_handle[m["handle"]]
    assert {"h_u", "h_end"} <= {m.get("handle") for m in got}        # text-only messages keep it
    assert not any(has_tool_blocks(m) and "handle" in m for m in got)  # tool rows never do


def test_truncated_result_is_rebuilt_but_its_call_message_stays_verbatim(tmp_path):
    msgs = history(8)
    scores = {f"c{i}": (1.0, 1.0) for i in range(8)}
    scores["c1"] = (1.0, 0.0)
    out, _ = go(msgs, fake_ask(scores), tmp_path, config=Config(keep_whole_tools=()))  # a Read is otherwise kept whole
    got = out["messages"]
    assert out["stats"]["truncated"] == 1
    rebuilt = next(m for m in got if m.get("toolResults", [{}])[0].get("tool_use_id") == "c1")
    assert "handle" not in rebuilt
    assert rebuilt["toolResults"][0]["text"].endswith("chars omitted; re-read src/m1.py for the full text]")
    call_msg = next(m for m in got if m["toolUses"] and m["toolUses"][0]["tool_use_id"] == "c1")
    assert call_msg == nohandle(msgs[3])  # call kept as it was, content-wise


def test_pinned_content_stays_verbatim_and_is_never_sent_to_jev(tmp_path):
    msgs = history(8, paths={1: "backend/migrations/001_init.sql"})
    config = Config(pin_paths=("backend/migrations/*.sql",))
    asked = []
    out, log = go(msgs, fake_ask({}, calls=asked), tmp_path, config=config)  # Jev drops everything
    got = out["messages"]
    assert asked and "c1" not in set().union(*asked)
    by_handle = {m["handle"]: m for m in msgs}
    assert nohandle(by_handle["h_r1"]) in got  # the pinned result: verbatim (no handle: tool row)
    # The pinned call's assistant message is merged with the remnant of dropped call c0's message,
    # so it loses its handle, but the call itself (input and outcome) is carried over unchanged.
    assert msgs[3]["toolUses"][0] in [u for m in got for u in m["toolUses"]]
    assert {"c0", "c2"}.isdisjoint(ids(got, "toolUses", "tool_use_id"))  # unpinned calls dropped
    entry = json.loads(log.read_text(encoding="utf-8").splitlines()[0])
    pinned = next(d for d in entry["decisions"] if d["call_id"] == "c1")
    assert pinned["action"] == "keep" and pinned["reason"].startswith("pinned path")


def test_off_switch_gives_a_fallback(tmp_path):
    off = tmp_path / "jev-compaction.off"
    off.write_text("", encoding="utf-8")
    called = []
    out = hook.run(json.dumps({"trigger": "manual", "messages": history(8)}),
                   ask=fake_ask({}, calls=called), off_path=off, log_path=tmp_path / "log.jsonl")
    assert out == {"fallback": "off switch"} and not called


def test_jev_error_gives_a_fallback_and_is_logged(tmp_path):
    def broken(state, questions):
        raise JevError("HTTP 500 from upstream")
    out, log = go(history(8), broken, tmp_path)
    assert set(out) == {"fallback"}
    assert out["fallback"].startswith("CompactionFailed") and "HTTP 500" in out["fallback"]
    entry = json.loads(log.read_text(encoding="utf-8").splitlines()[0])
    assert entry["status"] == "fallback" and entry["trigger"] == "manual"


@pytest.mark.parametrize("raw", ["not json", "", "[]", '{"trigger": "auto"}',
                                 '{"messages": []}', '{"messages": [{"role": "system"}]}',
                                 '{"messages": [{"nope": 1}]}'])
def test_malformed_stdin_gives_a_fallback(raw, tmp_path):
    stdout = io.StringIO()
    code = hook.main(io.StringIO(raw), stdout, ask=fake_ask({}),
                     off_path=tmp_path / "absent.off", log_path=tmp_path / "log.jsonl")
    assert code == 0
    assert set(json.loads(stdout.getvalue())) == {"fallback"}


def test_output_and_log_never_contain_the_key(tmp_path, monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", FAKE_KEY)
    # success path
    ok, log = go(history(8), fake_ask({f"c{i}": (1.0, 1.0) for i in range(8)}), tmp_path)
    assert "messages" in ok

    # an upstream error that echoes the key back in its body
    def leaky(state, questions):
        raise JevError(f"HTTP 401 from https://x: bad token {FAKE_KEY}")
    bad, _ = go(history(8), leaky, tmp_path)
    assert "fallback" in bad and "[redacted]" in bad["fallback"]
    blob = json.dumps(ok) + json.dumps(bad) + log.read_text(encoding="utf-8")
    assert FAKE_KEY not in blob


def test_log_holds_decisions_but_never_message_text(tmp_path):
    msgs = history(8)
    msgs[0]["text"] = "SECRET-PROMPT-TEXT"
    msgs[3]["toolUses"][0]["input"]["file_path"] = "SECRET-PATH-VALUE"
    scores = {f"c{i}": (1.0, 1.0) for i in range(8)}
    scores["c0"] = (0.1, 0.2)
    _, log = go(msgs, fake_ask(scores), tmp_path)
    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert set(entry) >= {"time", "trigger", "stats", "decisions"}
    assert entry["decisions"][0] == {"call_id": "c0", "tool": "Read", "action": "drop",
                                     "reason": "scored", "call_p": 0.1, "result_p": 0.2}
    assert "SECRET" not in lines[0]


def test_module_runs_as_a_subprocess_and_honours_the_off_switch(tmp_path):
    (tmp_path / ".claude").mkdir()
    (tmp_path / ".claude" / hook.OFF_SWITCH_NAME).write_text("", encoding="utf-8")
    env = dict(os.environ, USERPROFILE=str(tmp_path), HOME=str(tmp_path))
    proc = subprocess.run([sys.executable, "-m", "jev_compaction.hook"], cwd=ROOT, env=env,
                          input='{"trigger": "manual", "messages": []}', capture_output=True,
                          text=True, timeout=30)
    assert proc.returncode == 0
    assert json.loads(proc.stdout) == {"fallback": "off switch"}


def test_message_with_trimmed_written_content_is_changed_and_loses_its_handle(tmp_path):
    big = "def f(x):\n    return x + 1\n" * 100
    msgs = history(8)
    msgs[1] = {"role": "assistant", "text": "writing", "handle": "h_write",
               "toolUses": [{"tool_use_id": "c0", "tool": "Write",
                             "input": {"file_path": "src/new.py", "content": big}}]}
    msgs[2] = result("h_r0", "c0", "File created successfully")
    scores = {f"c{i}": (1.0, 1.0) for i in range(8)}
    out, log = go(msgs, fake_ask(scores), tmp_path, cwd="C:/projects/proj")
    got = out["messages"]
    changed = next(m for m in got if m["toolUses"] and m["toolUses"][0]["tool_use_id"] == "c0")
    assert "handle" not in changed                                    # changed: no handle
    use = changed["toolUses"][0]
    assert use["tool_use_id"] == "c0" and use["tool"] == "Write"
    assert use["input"]["file_path"] == "src/new.py"
    assert use["input"]["content"].startswith(big[:400]) and "chars of written content omitted" in use["input"]["content"]
    assert len(use["input"]["content"]) < len(big)
    by_handle = {m["handle"]: m for m in msgs}
    for m in got:                       # everything else keeps its handle and content
        if "handle" in m:
            assert m == by_handle[m["handle"]]
    entry = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
    assert next(d for d in entry["decisions"] if d["call_id"] == "c0")["reason"] == "written content trimmed"


def test_trimmed_use_drops_its_result_and_text_copies_but_keeps_the_tool_result(tmp_path):
    big = "def f(x):\n    return x + 1\n" * 100
    msgs = history(8)
    msgs[1] = {"role": "assistant", "text": "writing", "handle": "h_write",
               "toolUses": [{"tool_use_id": "c0", "tool": "Write",
                             "input": {"file_path": "src/new.py", "content": big},
                             "text": "File created successfully", "result": {"type": "create", "content": big},
                             "isError": False}]}
    msgs[2] = result("h_r0", "c0", "File created successfully")
    scores = {f"c{i}": (1.0, 1.0) for i in range(8)}
    out, _ = go(msgs, fake_ask(scores), tmp_path, cwd="C:/projects/proj")
    changed = next(m for m in out["messages"] if m["toolUses"] and m["toolUses"][0]["tool_use_id"] == "c0")
    use = changed["toolUses"][0]
    assert "result" not in use and "text" not in use          # the written content copies are gone
    assert use["isError"] is False and use["input"]["file_path"] == "src/new.py"
    assert big not in json.dumps(changed)
    kept = next(m for m in out["messages"] if m.get("toolResults") and m["toolResults"][0]["tool_use_id"] == "c0")
    assert kept["toolResults"][0]["tool_use_id"] == "c0"      # the tool_result itself is still there


def test_untrimmed_use_keeps_its_result_and_text(tmp_path):
    msgs = history(8)
    scores = {f"c{i}": (1.0, 1.0) for i in range(8)}
    out, _ = go(msgs, fake_ask(scores), tmp_path)
    kept = next(m for m in out["messages"] if m["toolUses"] and m["toolUses"][0]["tool_use_id"] == "c3")
    assert "text" in kept["toolUses"][0] and "result" in kept["toolUses"][0]


def test_trimmed_calls_tool_result_loses_its_structured_result_copy_and_its_handle(tmp_path):
    big = "def f(x):\n    return x + 1\n" * 100
    msgs = history(8)
    msgs[1] = {"role": "assistant", "text": "writing", "handle": "h_write",
               "toolUses": [{"tool_use_id": "c0", "tool": "Write",
                             "input": {"file_path": "src/new.py", "content": big}}]}
    msgs[2] = {"role": "user", "text": "", "toolUses": [], "handle": "h_wres",
               "toolResults": [{"tool_use_id": "c0", "text": "File created successfully", "isError": False,
                                "result": {"type": "create", "content": big}}]}
    scores = {f"c{i}": (1.0, 1.0) for i in range(8)}
    out, _ = go(msgs, fake_ask(scores), tmp_path, cwd="C:/projects/proj")
    changed = next(m for m in out["messages"] if m.get("toolResults") and m["toolResults"][0]["tool_use_id"] == "c0")
    assert "handle" not in changed
    assert changed["toolResults"][0]["text"] == "File created successfully" and "result" not in changed["toolResults"][0]
    assert big not in json.dumps(out["messages"])
    other = next(m for m in out["messages"] if m.get("toolResults") and m["toolResults"][0]["tool_use_id"] == "c3")
    assert other == nohandle(next(m for m in msgs if m["handle"] == "h_r3"))   # untrimmed: same content


def test_no_message_with_tool_blocks_keeps_its_handle_but_text_messages_do(tmp_path):
    msgs = history(8)
    out, _ = go(msgs, fake_ask({f"c{i}": (1.0, 1.0) for i in range(8)}), tmp_path)
    for m in out["messages"]:
        if m.get("toolUses") or m.get("toolResults"):
            assert "handle" not in m, m
    assert {"h_u", "h_end"} <= {m.get("handle") for m in out["messages"]}


def test_without_a_cwd_written_content_is_not_trimmed(tmp_path):
    big = "def f(x):\n    return x + 1\n" * 100
    msgs = history(8)
    msgs[1] = {"role": "assistant", "text": "writing", "handle": "h_write",
               "toolUses": [{"tool_use_id": "c0", "tool": "Write",
                             "input": {"file_path": "src/new.py", "content": big}}]}
    msgs[2] = result("h_r0", "c0", "File created successfully")
    out, _ = go(msgs, fake_ask({f"c{i}": (1.0, 1.0) for i in range(8)}), tmp_path)   # no cwd in the event
    use = next(m for m in out["messages"] if m["toolUses"] and m["toolUses"][0]["tool_use_id"] == "c0")["toolUses"][0]
    assert use["input"]["content"] == big
