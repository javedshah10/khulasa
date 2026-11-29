"""Budget-mode compaction tests for old tool inputs."""
import hashlib
import json

from jev_compaction.core import Config, compact


def use(call_id, tool, **tool_input):
    return {"type": "tool_use", "id": call_id, "name": tool, "input": tool_input}


def result(call_id, content):
    return {"type": "tool_result", "tool_use_id": call_id, "content": content}


def history(items):
    messages = [{"role": "user", "content": "begin"}]
    for call_id, tool, tool_input, output in items:
        messages.append({"role": "assistant", "content": [use(call_id, tool, **tool_input)]})
        messages.append({"role": "user", "content": [result(call_id, output)]})
    messages.append({"role": "assistant", "content": "done"})
    return messages


def fake_ask(scores=None):
    scores = scores or {}

    def ask(state, questions):
        answers = {}
        for name in questions:
            call_id, kind = name.rsplit(":", 1)
            pair = scores.get(call_id, (0.9, 0.9))
            answers[name] = {"noul": pair[0] if kind == "call" else pair[1]}
        return {"answers": answers}

    return ask


def tool_uses(messages):
    return {block["id"]: block for message in messages
            if isinstance(message.get("content"), list) for block in message["content"]
            if isinstance(block, dict) and block.get("type") == "tool_use"}


def tool_results(messages):
    return {block["tool_use_id"]: block for message in messages
            if isinstance(message.get("content"), list) for block in message["content"]
            if isinstance(block, dict) and block.get("type") == "tool_result"}


def test_long_old_command_body_is_trimmed_recent_command_is_untouched_and_pairing_survives():
    body_lines = [f"body line {index:03d}" for index in range(80)]
    old_command = "head\n" + "\n".join(body_lines) + "\ntail"
    recent_command = "R" * 700
    messages = history([
        ("old", "Bash", {"command": old_command, "description": "old task", "extra": {"n": 3}},
         "old result kept below"),
        ("recent", "PowerShell", {"command": recent_command}, "recent result"),
    ])

    compacted = compact(messages, Config(mode="budget", keep_recent=1), fake_ask())

    uses = tool_uses(compacted.messages)
    results = tool_results(compacted.messages)
    omitted_chars = sum(len(line) + 1 for line in body_lines)
    marker = (f"[… {len(body_lines)} lines omitted ({omitted_chars} chars); the command already ran "
              "and its result is kept …]")
    expected = "head\n" + marker + "\ntail"
    assert uses["old"]["input"] == {"command": expected, "description": "old task", "extra": {"n": 3}}
    assert uses["recent"]["input"]["command"] == recent_command
    assert set(uses) == set(results) == {"old", "recent"}
    assert all(isinstance(block["input"], dict) for block in uses.values())
    assert json.loads(json.dumps(uses["old"]["input"])) == uses["old"]["input"]
    assert results["old"]["content"] == "old result kept below"
    assert compacted.stats["inputs_trimmed"] == 1
    assert compacted.stats["input_chars_saved"] == len(old_command) - len(expected)


def test_pin_matching_command_is_untouched():
    command = "x" * 320 + " PINME " + "y" * 400
    messages = history([("pinned", "Bash", {"command": command}, "completed")])

    compacted = compact(messages, Config(mode="budget", keep_recent=0, pin_patterns=("PINME",)),
                        fake_ask())

    assert tool_uses(compacted.messages)["pinned"]["input"]["command"] == command
    # Budget mode does not pin a call from command text alone, but a matching line is protected,
    # so the command stays whole.
    assert not compacted.decisions[0].reason.startswith("pinned")
    assert compacted.stats["inputs_trimmed"] == 0


def test_short_command_is_untouched():
    command = "s" * 599
    messages = history([("short", "Bash", {"command": command}, "completed")])

    compacted = compact(messages, Config(mode="budget", keep_recent=0), fake_ask())

    assert tool_uses(compacted.messages)["short"]["input"]["command"] == command
    assert compacted.stats["inputs_trimmed"] == 0


def test_existing_write_outside_cwd_trims_only_in_budget_mode(tmp_path):
    cwd = tmp_path / "session"
    cwd.mkdir()
    outside = tmp_path / "scratchpad.txt"
    content = "W" * 700
    outside.write_text(content, encoding="utf-8")
    messages = history([("write", "Write", {"file_path": str(outside), "content": content},
                         "File updated successfully")])
    scores = {"write": (0.9, 0.9)}

    budget = compact(messages, Config(mode="budget", keep_recent=0, cwd=str(cwd)), fake_ask(scores))
    classic = compact(messages, Config(mode="classic", keep_recent=0, cwd=str(cwd)), fake_ask(scores))

    budget_content = tool_uses(budget.messages)["write"]["input"]["content"]
    classic_input = tool_uses(classic.messages)["write"]["input"]
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]
    assert budget_content == (f"[written content omitted: {len(content)} chars; the file on disk "
                              f"still matches it (sha256 {digest}); re-read {outside}]")
    assert classic_input == {"file_path": str(outside), "content": content}
    assert budget.stats["inputs_trimmed"] == 1
    assert budget.stats["input_chars_saved"] == len(content) - len(budget_content)
    assert classic == compact(messages, Config(mode="classic", keep_recent=0, cwd=str(cwd)),
                              fake_ask(scores))


def test_write_to_missing_file_keeps_content_whole(tmp_path):
    missing = tmp_path / "gone.txt"
    content = "M" * 700
    messages = history([("missing", "Write", {"file_path": str(missing), "content": content},
                         "File created successfully")])

    compacted = compact(messages, Config(mode="budget", keep_recent=0, cwd=str(tmp_path)), fake_ask())

    assert tool_uses(compacted.messages)["missing"]["input"]["content"] == content
    assert compacted.stats["inputs_trimmed"] == 0


def test_write_followed_by_overwrite_keeps_first_content_whole(tmp_path):
    path = tmp_path / "kept.txt"
    first, second = "A" * 700, "B" * 700
    path.write_text(second, encoding="utf-8")
    messages = history([
        ("first", "Write", {"file_path": str(path), "content": first}, "File created successfully"),
        ("second", "Write", {"file_path": str(path), "content": second}, "File updated successfully"),
    ])

    compacted = compact(messages, Config(mode="budget", keep_recent=0, cwd=str(tmp_path)), fake_ask())

    uses = tool_uses(compacted.messages)
    assert uses["first"]["input"]["content"] == first
    digest = hashlib.sha256(second.encode("utf-8")).hexdigest()[:12]
    assert uses["second"]["input"]["content"] == (
        f"[written content omitted: {len(second)} chars; the file on disk still matches it "
        f"(sha256 {digest}); re-read {path}]")
    assert compacted.stats["inputs_trimmed"] == 1


def test_small_old_user_text_is_kept_verbatim():
    marker = "[earlier conversation compacted: see the resume card]"
    old_text = "x" * (len(marker) - 1) + "\n618 passed"
    messages = [{"role": "user", "content": old_text}]
    messages.extend({"role": "assistant" if index % 2 else "user", "content": f"recent {index}"}
                    for index in range(6))

    compacted = compact(messages, Config(mode="budget"), fake_ask())

    assert compacted.messages[0]["content"] == old_text
    assert compacted.stats["text_messages_compacted"] == 0


def test_classic_mode_keeps_long_old_command_byte_for_byte():
    command = "c" * 800
    messages = history([("classic", "Bash", {"command": command}, "completed")])
    scores = {"classic": (0.9, 0.9)}

    default = compact(messages, Config(keep_recent=0), fake_ask(scores))
    explicit = compact(messages, Config(mode="classic", keep_recent=0), fake_ask(scores))

    assert default == explicit
    assert tool_uses(default.messages)["classic"]["input"]["command"] == command
