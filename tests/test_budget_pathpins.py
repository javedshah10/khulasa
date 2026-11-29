"""Contracts for budget-mode shell path pins, inbound messages, and moved files."""
import hashlib
import json

from jev_compaction.core import Config, compact


def use(call_id, tool="Bash", **tool_input):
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


def test_cat_pinned_file_points_only_when_current_content_matches(tmp_path):
    path = tmp_path / "HANDOVER.md"
    content = "\n".join(f"handover line {index:02d}" for index in range(40)) + "\n"
    path.write_text(content, encoding="utf-8")
    messages = history([("same", "Bash", {"command": "cat HANDOVER.md"}, content)])
    config = Config(mode="budget", keep_recent=0, cwd=str(tmp_path),
                    pin_paths=("HANDOVER.md",), pin_patterns=())

    pointed = compact(messages, config, fake_ask())

    output = tool_results(pointed.messages)["same"]["content"]
    digest = hashlib.sha256("\n".join(content.splitlines()).encode("utf-8")).hexdigest()[:12]
    assert output == (f"[output omitted: HANDOVER.md lines 1–40, unchanged on disk "
                      f"(sha256 {digest}); re-read it]")
    assert pointed.stats["shell_prints_pointed"] == 1

    path.write_text("changed current file\n", encoding="utf-8")
    stale = compact(messages, config, fake_ask())
    assert tool_results(stale.messages)["same"]["content"] == content
    assert stale.decisions[0].action == "keep"


def test_sed_range_pointer_names_the_matching_current_lines(tmp_path):
    path = tmp_path / "P"
    # Lines long enough that the pointer is shorter than the output (never-grow rule).
    lines = [word + " " + "x" * 80 for word in ("one", "two", "three", "four", "five")]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    output = "\n".join(lines[1:4]) + "\n"
    messages = history([("sed", "Bash", {"command": "sed -n 2,4p P"}, output)])

    compacted = compact(messages, Config(mode="budget", keep_recent=0, cwd=str(tmp_path),
                                          pin_paths=("P",), pin_patterns=()), fake_ask())

    pointer = tool_results(compacted.messages)["sed"]["content"]
    digest = hashlib.sha256("\n".join(lines[1:4]).encode("utf-8")).hexdigest()[:12]
    assert pointer == (f"[output omitted: P lines 2–4, unchanged on disk "
                       f"(sha256 {digest}); re-read it]")


def test_nonprint_shell_path_pin_is_scored_and_output_keeps_path_lines():
    output_lines = ["diff output start"]
    output_lines.extend(f"unrelated diff line {index:03d} " + "x" * 24 for index in range(60))
    output_lines.extend(["diff --git a/WORKBOARD.md b/WORKBOARD.md", "unrelated diff end"])
    output = "\n".join(output_lines)
    messages = history([("diff", "Bash", {"command": "git diff -U0 -- WORKBOARD.md"}, output)])

    compacted = compact(messages, Config(mode="budget", keep_recent=0, pin_paths=("WORKBOARD.md",),
                                          pin_patterns=(), low_head_tail_chars=240),
                        fake_ask({"diff": (0.1, 0.1)}))

    trimmed = tool_results(compacted.messages)["diff"]["content"]
    assert compacted.stats["shell_path_pins_scored"] == 1
    assert compacted.decisions[0].reason == "budget: low head+tail (command)"
    assert "diff --git a/WORKBOARD.md b/WORKBOARD.md" in trimmed
    assert "unrelated diff line 030" not in trimmed


def test_cd_python_heredoc_editing_pinned_file_is_scored_and_keeps_first_line():
    command = "cd X && python - <<'EOF'\n" + "\n".join(
        f"edit operation {index:03d} " + "z" * 32 for index in range(40))
    command += "\nwrite HANDOVER.md\nEOF"
    output = "result line " + "r" * 800
    messages = history([("edit", "Bash", {"command": command}, output)])

    compacted = compact(messages, Config(mode="budget", keep_recent=0, pin_paths=("HANDOVER.md",),
                                          pin_patterns=()), fake_ask({"edit": (0.1, 0.1)}))

    trimmed = tool_uses(compacted.messages)["edit"]["input"]["command"]
    assert compacted.stats["shell_path_pins_scored"] == 1
    assert trimmed.startswith("cd X && python - <<'EOF'\n")
    assert len(trimmed) < len(command)


def test_inbox_print_and_short_message_id_output_stay_whole(tmp_path):
    inbox = tmp_path / "Claude" / "Learning" / "discord" / "inbox"
    inbox.mkdir(parents=True)
    message_path = inbox / "42.txt"
    message = "message_id: 42\nbody: please review the quotation\n"
    message_path.write_text(message, encoding="utf-8")
    tiny = "prefix " + "t" * 500 + "\nmessage_id: tiny\n" + "b" * 1_450
    messages = history([
        ("inbox", "Bash", {"command": "cat messages/inbox/42.txt"}, message),
        ("tiny", "Bash", {"command": "tail -2 watcher-output.txt"}, tiny),
    ])

    compacted = compact(messages, Config(
        mode="budget", keep_recent=0, cwd=str(tmp_path),
        pin_paths=("messages/*",), pin_patterns=(),
        inbound_message_globs=("messages/inbox/*",),
    ), fake_ask({"inbox": (0.1, 0.1), "tiny": (0.1, 0.1)}))

    results = tool_results(compacted.messages)
    assert results["inbox"]["content"] == message
    assert results["tiny"]["content"] == tiny
    assert compacted.stats["inbound_messages_kept"] == 2


def test_long_watcher_output_keeps_both_message_bodies_and_trims_noise():
    first_body = "Cross-session text: please check the approved vendor wording."
    second_body = "Another cross-session body, quoted exactly as received."
    output = "\n".join([
        "watcher header", *[f"ordinary output {index:03d} " + "x" * 50 for index in range(42)],
        "message_listen: watching inbox/42.txt", "[exited with code 0]",
        "message_id: first", "author: user-a", first_body, "",
        *[f"ordinary middle {index:03d} " + "y" * 50 for index in range(42)],
        "message_id: second", "author: user-b", second_body, "",
        *[f"ordinary tail {index:03d} " + "z" * 50 for index in range(42)],
        "watcher footer",
    ])
    messages = history([("watch", "Bash", {"command": "tail -500 watcher-output.txt"}, output)])

    compacted = compact(messages, Config(mode="budget", keep_recent=0,
                                          pin_patterns=(r"message_(?:listen|post)",),
                                          low_head_tail_chars=240),
                        fake_ask({"watch": (0.1, 0.1)}))

    trimmed = tool_results(compacted.messages)["watch"]["content"]
    assert len(output) >= 9_000
    assert len(trimmed) < len(output)
    assert "message_id: first\nauthor: user-a\n" + first_body in trimmed
    assert "message_id: second\nauthor: user-b\n" + second_body in trimmed
    assert "message_listen: watching inbox/42.txt" not in trimmed
    assert "[exited with code 0]" not in trimmed
    assert compacted.stats["inbound_messages_kept"] == 2


def test_long_message_block_is_capped_at_1500_chars():
    body = "verbatim cross-session text " + "m" * 2_000
    output = "\n".join([*[f"output {index:03d} " + "x" * 60 for index in range(50)],
                          "message_id: capped", body, "",
                          *[f"tail {index:03d} " + "y" * 60 for index in range(50)]])
    messages = history([("cap", "Bash", {"command": "tail -500 watcher-output.txt"}, output)])

    compacted = compact(messages, Config(mode="budget", keep_recent=0, pin_patterns=(),
                                          low_head_tail_chars=240),
                        fake_ask({"cap": (0.1, 0.1)}))

    trimmed = tool_results(compacted.messages)["cap"]["content"]
    prefix = "message_id: capped\n"
    retained_body = body[:1_500 - len(prefix)]
    assert prefix + retained_body in trimmed
    assert prefix + body not in trimmed


def test_write_hash_pointer_follows_moved_teammate_file_and_mismatch_stays_whole(tmp_path):
    done = tmp_path / "docs" / "mailbox" / "from-teammate" / "done"
    done.mkdir(parents=True)
    content = "teammate ruling\n" * 100
    (done / "x.md").write_text(content, encoding="utf-8")
    (done / "y.md").write_text("different current ruling", encoding="utf-8")
    wrong = "submitted ruling\n" * 100
    messages = history([
        ("same", "Write", {"file_path": "docs/mailbox/from-teammate/x.md", "content": content},
         "File updated successfully"),
        ("different", "Write", {"file_path": "docs/mailbox/from-teammate/y.md", "content": wrong},
         "File updated successfully"),
    ])

    compacted = compact(messages, Config(
        mode="budget", keep_recent=0, cwd=str(tmp_path),
        pin_paths=("docs/mailbox/from-teammate/*",),
        moved_dirs=(("docs/mailbox/from-teammate/", "docs/mailbox/from-teammate/done/"),),
    ), fake_ask())

    uses = tool_uses(compacted.messages)
    # The pointer carries the hash of the CURRENT bytes on disk (CRLF on Windows).
    digest = hashlib.sha256((done / "x.md").read_bytes()).hexdigest()[:12]
    assert uses["same"]["input"]["content"] == (
        f"[written content omitted: {len(content)} chars; the file on disk still matches it "
        f"(sha256 {digest}); re-read docs/mailbox/from-teammate/done/x.md]")
    assert uses["different"]["input"]["content"] == wrong
    assert compacted.stats["writes_hash_matched"] == 1
    assert compacted.stats["writes_kept_hash_mismatch"] == 1
    assert compacted.stats["moved_files_found"] == 2


def test_read_and_heredoc_pointers_follow_moved_file(tmp_path):
    done = tmp_path / "docs" / "mailbox" / "from-teammate" / "done"
    done.mkdir(parents=True)
    lines = [f"ruling line {index:02d}" for index in range(40)]
    content = "\n".join(lines) + "\n"
    (done / "x.md").write_text(content, encoding="utf-8")
    read_output = "\n".join(f"{index + 1}\t{line}" for index, line in enumerate(lines))
    heredoc_body = "\n".join(f"heredoc ruling {index:02d}" for index in range(40))
    (done / "y.md").write_text(heredoc_body + "\n", encoding="utf-8")
    print_body = "\n".join(f"printed ruling {index:02d}" for index in range(40)) + "\n"
    (done / "z.md").write_text(print_body, encoding="utf-8")
    command = "cat > docs/mailbox/from-teammate/y.md <<'END'\n" + heredoc_body + "\nEND"
    messages = history([
        ("read", "Read", {"file_path": "docs/mailbox/from-teammate/x.md"}, read_output),
        ("here", "Bash", {"command": command}, "written"),
        ("print", "Bash", {"command": "cat docs/mailbox/from-teammate/z.md"}, print_body),
    ])
    config = Config(
        mode="budget", keep_recent=0, cwd=str(tmp_path),
        pin_paths=("docs/mailbox/from-teammate/*",), pin_patterns=(),
        moved_dirs=(("docs/mailbox/from-teammate/", "docs/mailbox/from-teammate/done/"),),
    )

    compacted = compact(messages, config, fake_ask())

    results = tool_results(compacted.messages)
    read_digest = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()[:12]
    assert results["read"]["content"] == (
        f"[Read output omitted: lines 1–40 of docs/mailbox/from-teammate/done/x.md, "
        f"unchanged on disk (sha256 {read_digest}); re-read it]")
    heredoc_input = tool_uses(compacted.messages)["here"]["input"]["command"]
    assert "identical to docs/mailbox/from-teammate/done/y.md on disk" in heredoc_input
    print_pointer = results["print"]["content"]
    assert "docs/mailbox/from-teammate/done/z.md lines 1–40" in print_pointer
    assert compacted.stats["moved_files_found"] == 3


def test_path_and_value_pinned_command_uses_value_pin_output_rule():
    output = "head\n" + "ordinary output\n" * 80 + "PINME approved wording\n" + "tail\n" * 80
    messages = history([("both", "Bash", {"command": "git diff -- WORKBOARD.md"}, output)])

    compacted = compact(messages, Config(mode="budget", keep_recent=0,
                                          pin_paths=("WORKBOARD.md",), pin_patterns=("PINME",)),
                        fake_ask())

    # Existing value-pin rule for a long output: keep the matching lines.
    assert compacted.decisions[0].reason == "pinned value (lines kept)"
    trimmed = tool_results(compacted.messages)["both"]["content"]
    assert "PINME approved wording" in trimmed
    assert len(trimmed) < len(output)


def test_classic_mode_remains_byte_identical_for_path_pin_calls():
    command = "git diff -- WORKBOARD.md"
    output = "whole result\n" + "detail\n" * 100
    messages = history([("classic", "Bash", {"command": command}, output)])

    compacted = compact(messages, Config(mode="classic", keep_recent=0,
                                          pin_paths=("WORKBOARD.md",), pin_patterns=()), fake_ask())

    assert json.dumps(compacted.messages, ensure_ascii=False) == json.dumps(
        messages, ensure_ascii=False)


def test_shell_command_text_alone_does_not_pin_in_budget_mode():
    # Broad environment-variable matches pinned nearly every command, including long inputs.
    command = 'Q=$(printenv X); PYTHONIOENCODING=utf-8 python run.py "$MESSAGE_URL"'
    output = "line of ordinary output\n" * 60
    messages = history([("env", "Bash", {"command": command}, output)])

    budget = compact(messages, Config(mode="budget", keep_recent=0,
                                      pin_patterns=(r"\$\{?[A-Z][A-Z0-9_]{2,}\}?",)), fake_ask())
    classic = compact(messages, Config(mode="classic", keep_recent=0,
                                       pin_patterns=(r"\$\{?[A-Z][A-Z0-9_]{2,}\}?",)), fake_ask())

    assert not budget.decisions[0].reason.startswith("pinned value")
    assert classic.decisions[0].reason.startswith("pinned value")


def test_shipped_pins_json_passes_inbound_globs_and_moved_dirs():
    from jev_compaction.hook import load_config
    config = load_config(r"C:/projects/owned-example")[0]
    assert config.inbound_message_globs
    assert ("docs/mailbox/from-teammate/", "docs/mailbox/from-teammate/done/") in config.moved_dirs
