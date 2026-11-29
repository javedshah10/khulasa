"""Offline contract tests for the opt-in token-budget compaction mode."""
import copy
import hashlib
import json

from jev_compaction import hook
from jev_compaction.core import Config, compact


def use(call_id, tool="Bash", **tool_input):
    return {"type": "tool_use", "id": call_id, "name": tool, "input": tool_input}


def result(call_id, content):
    return {"type": "tool_result", "tool_use_id": call_id, "content": content}


def history(items):
    """Build alternating messages from (id, tool, input, result) rows."""
    messages = [{"role": "user", "content": "begin"}]
    for call_id, tool, tool_input, output in items:
        messages.append({"role": "assistant", "content": [
            {"type": "text", "text": f"step {call_id}"},
            use(call_id, tool, **tool_input),
        ]})
        messages.append({"role": "user", "content": [result(call_id, output)]})
    messages.append({"role": "assistant", "content": "done"})
    return messages


def fake_ask(scores):
    """Return configured scores without network access; unspecified calls score zero."""
    def ask(state, questions):
        answers = {}
        for name in questions:
            call_id, kind = name.rsplit(":", 1)
            pair = scores.get(call_id, (0.0, 0.0))
            answers[name] = {"noul": pair[0] if kind == "call" else pair[1]}
        return {"answers": answers}
    return ask


def result_texts(messages):
    return {block["tool_use_id"]: block["content"]
            for message in messages if isinstance(message.get("content"), list)
            for block in message["content"]
            if isinstance(block, dict) and block.get("type") == "tool_result"}


def test_highest_rank_fills_category_budget_then_head_tail_trims_next():
    messages = history([
        ("high", "Bash", {"command": "echo high"}, "H" * 600),
        ("low", "Bash", {"command": "echo low"}, "L" * 600),
    ])
    config = Config(mode="budget", keep_recent=0, budgets_tokens={"command": 150})

    compacted = compact(messages, config, fake_ask({"high": (0.9, 0.8), "low": (0.4, 0.3)}))

    outputs = result_texts(compacted.messages)
    assert outputs["high"] == "H" * 600
    assert outputs["low"] == ("L" * 280 + "\n" + "L" * 120
                               + "\n[compacted: 200 chars omitted; re-run `echo low` for the full text]")
    decisions = {decision.call_id: decision for decision in compacted.decisions}
    assert decisions["high"].reason == "budget: kept (command)"
    assert decisions["low"].reason == "budget: head+tail (command)"
    assert decisions["low"].category == "command"


def test_category_budgets_are_independent():
    messages = history([
        ("cmd", "Bash", {"command": "echo cmd"}, "C" * 600),
        ("read", "Read", {"file_path": "src/read.py"}, "R" * 600),
    ])
    config = Config(mode="budget", keep_recent=0,
                    budgets_tokens={"command": 150, "read": 150})

    compacted = compact(messages, config, fake_ask({"cmd": (0.9, 0.9), "read": (0.8, 0.8)}))

    assert result_texts(compacted.messages) == {"cmd": "C" * 600, "read": "R" * 600}
    assert compacted.stats["budget_used"]["command"] == 150
    assert compacted.stats["budget_used"]["read"] == 150


def test_equal_rank_prefers_newer_call():
    messages = history([
        ("old", "Bash", {"command": "echo old"}, "O" * 700),
        ("new", "Bash", {"command": "echo new"}, "N" * 700),
    ])
    config = Config(mode="budget", keep_recent=0, budgets_tokens={"command": 175})

    compacted = compact(messages, config, fake_ask({"old": (0.7, 0.7), "new": (0.7, 0.7)}))

    outputs = result_texts(compacted.messages)
    assert outputs["new"] == "N" * 700
    assert outputs["old"].startswith("O" * 280 + "\n" + "O" * 120)
    assert "300 chars omitted" in outputs["old"]


def test_pins_and_recent_calls_are_unchanged_and_do_not_use_budget():
    pinned_value = "x" * 600 + "\n618 passed\n" + "y" * 150
    messages = history([
        ("path-pin", "Bash", {"command": "cat docs/critical.md"}, "P" * 700),
        ("value-pin", "Bash", {"command": "pytest -q"}, pinned_value),
        ("recent", "Bash", {"command": "echo recent"}, "R" * 700),
    ])
    config = Config(mode="budget", keep_recent=1, pin_paths=("docs/critical.md",),
                    budgets_tokens={"command": 0})

    compacted = compact(messages, config, fake_ask({}))

    outputs = result_texts(compacted.messages)
    decisions = {decision.call_id: decision for decision in compacted.decisions}
    assert outputs["path-pin"] == "P" * 700
    assert outputs["value-pin"].startswith("x" * 400)
    assert "618 passed" in outputs["value-pin"]
    assert outputs["recent"] == "R" * 700
    assert decisions["path-pin"].reason.startswith("pinned path")
    assert decisions["value-pin"].reason == "pinned value (lines kept)"
    assert decisions["recent"].reason == "recent"
    assert compacted.stats["budget_used"]["command"] == 0


def test_budget_mode_never_drops_a_result():
    messages = history([
        ("a", "Bash", {"command": "echo a"}, "A" * 700),
        ("b", "Bash", {"command": "echo b"}, "B" * 700),
    ])

    compacted = compact(messages, Config(mode="budget", keep_recent=0,
                                         budgets_tokens={"command": 0}), fake_ask({}))

    assert all(decision.action != "drop" for decision in compacted.decisions)
    assert compacted.stats["dropped"] == 0
    assert set(result_texts(compacted.messages)) == {"a", "b"}


def test_no_recovery_pointer_keeps_result_whole():
    messages = history([
        ("pointer", "Bash", {"command": "echo pointer"}, "P" * 700),
        ("no-pointer", "Task", {"prompt": "work"}, "N" * 700),
    ])

    compacted = compact(messages, Config(mode="budget", keep_recent=0,
                                         budgets_tokens={"command": 0, "other": 0}),
                        fake_ask({"pointer": (0.9, 0.9), "no-pointer": (0.8, 0.8)}))

    outputs = result_texts(compacted.messages)
    decisions = {decision.call_id: decision for decision in compacted.decisions}
    assert outputs["pointer"].startswith("P" * 280 + "\n" + "P" * 120)
    assert outputs["no-pointer"] == "N" * 700
    assert decisions["no-pointer"].reason == "budget: kept (other)"
    assert compacted.stats["budget_used"]["other"] == 175


def test_old_user_text_stays_verbatim_and_old_assistant_text_is_cleared():
    messages = [
        # Long enough that the marker is shorter than the text (the small-text rule).
        {"role": "user", "content": "old request " + "x" * 200 + "\nPR #56 head 0e63b46 merged\n618 passed"},
        {"role": "assistant", "content": "old explanation " + "y" * 200},
    ]
    messages.extend({"role": "user" if index % 2 == 0 else "assistant",
                     "content": f"recent {index}"} for index in range(6))
    last_six = copy.deepcopy(messages[-6:])

    compacted = compact(messages, Config(mode="budget"), fake_ask({}))

    assert compacted.messages[0]["content"] == messages[0]["content"]
    assert compacted.messages[1]["content"] == "[earlier conversation compacted: see the resume card]"
    assert compacted.messages[-6:] == last_six
    assert compacted.stats["text_messages_compacted"] == 1


def test_tool_use_result_pairing_survives_budget_rebuild():
    messages = history([
        ("a", "Bash", {"command": "echo a"}, "A" * 700),
        ("b", "Read", {"file_path": "src/b.py"}, "B" * 700),
    ])

    compacted = compact(messages, Config(mode="budget", keep_recent=0,
                                         budgets_tokens={"command": 0, "read": 0}),
                        fake_ask({}))

    uses = {block["id"] for message in compacted.messages
            if isinstance(message.get("content"), list) for block in message["content"]
            if isinstance(block, dict) and block.get("type") == "tool_use"}
    results = {block["tool_use_id"] for message in compacted.messages
               if isinstance(message.get("content"), list) for block in message["content"]
               if isinstance(block, dict) and block.get("type") == "tool_result"}
    assert uses == results == {"a", "b"}
    assert all(decision.action != "drop" for decision in compacted.decisions)


def test_old_written_content_is_still_trimmed(tmp_path):
    # Budget mode trims written content only while the file still exists on disk.
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "new.py").write_text("W" * 600, encoding="utf-8")
    messages = history([
        ("write", "Write", {"file_path": "src/new.py", "content": "W" * 600},
         "File updated successfully"),
    ])

    compacted = compact(messages, Config(mode="budget", keep_recent=0, cwd=str(tmp_path)),
                        fake_ask({"write": (0.9, 0.9)}))

    call = next(block for message in compacted.messages
                if isinstance(message.get("content"), list) for block in message["content"]
                if isinstance(block, dict) and block.get("type") == "tool_use")
    digest = hashlib.sha256(("W" * 600).encode("utf-8")).hexdigest()[:12]
    assert call["input"]["content"] == (
        f"[written content omitted: 600 chars; the file on disk still matches it "
        f"(sha256 {digest}); re-read src/new.py]")
    assert compacted.decisions[0].reason == "budget: kept (other)"
    assert compacted.stats["trimmed"] == 1


def test_default_classic_matches_explicit_classic_scenario():
    messages = history([
        ("keep", "Bash", {"command": "echo keep"}, "K" * 600),
        ("truncate", "Bash", {"command": "echo truncate"}, "T" * 600),
        ("drop", "Bash", {"command": "echo drop"}, "D" * 600),
    ])
    options = {"keep_recent": 0, "keep_whole_tools": ()}
    scores = {"keep": (0.9, 0.9), "truncate": (0.9, 0.1), "drop": (0.0, 0.0)}

    default = compact(messages, Config(**options), fake_ask(scores))
    explicit = compact(messages, Config(mode="classic", **options), fake_ask(scores))

    assert default == explicit
    assert [decision.action for decision in default.decisions] == ["keep", "truncate", "drop"]


def test_budget_stats_fields_and_hook_payload_mode(tmp_path):
    # hook.run takes the engine's SessionMessage shape, not Anthropic API messages
    messages = [
        {"role": "user", "text": "begin", "toolUses": []},
        {"role": "assistant", "text": "step c0",
         "toolUses": [{"tool_use_id": "c0", "tool": "Bash", "input": {"command": "echo c0"}}]},
        {"role": "user", "text": "", "toolUses": [],
         "toolResults": [{"tool_use_id": "c0", "text": "X" * 600, "isError": False}]},
    ]
    payload = json.dumps({"mode": "budget", "messages": messages})
    log_file = tmp_path / "budget-log.jsonl"
    output = hook.run(payload, ask=fake_ask({}), off_path=tmp_path / "unused.off",
                      log_path=log_file, pins_path=tmp_path / "pins.json")

    assert "messages" in output
    assert "budget_used" in output["stats"]
    assert isinstance(output["stats"]["budget_used"], dict)
    assert "text_messages_compacted" in output["stats"]
    logged = json.loads(log_file.read_text(encoding="utf-8"))
    assert logged["decisions"][0]["category"] == "command"


def test_budget_mode_uses_the_rules_when_jev_is_down():
    import pytest
    from jev_compaction.core import CompactionFailed
    messages = history([
        ("a", "Bash", {"command": "echo a"}, "A" * 3000),
        ("b", "Bash", {"command": "echo b"}, "B" * 3000),
    ])

    def down(state, questions):
        raise ConnectionError("network unreachable")

    compacted = compact(messages, Config(mode="budget", keep_recent=0), down)
    assert "network unreachable" in compacted.stats["jev_unavailable"]
    assert compacted.stats["dropped"] == 0
    neutral = compact(messages, Config(mode="budget", keep_recent=0), fake_ask({"a": (0.5, 0.5), "b": (0.5, 0.5)}))
    assert compacted.messages == neutral.messages  # the same as every call scoring 0.5
    with pytest.raises(CompactionFailed):                                          # classic: built-in summary
        compact(messages, Config(keep_recent=0), down)
