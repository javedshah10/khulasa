"""Contracts for age-based budget compaction and transcript recovery pointers."""
import json
import re

from jev_compaction.core import Config, compact, pair_calls


def use(call_id, tool, **tool_input):
    return {"type": "tool_use", "id": call_id, "name": tool, "input": tool_input}


def result(call_id, content):
    return {"type": "tool_result", "tool_use_id": call_id, "content": content}


def history(items, extra_user=None):
    messages = [{"role": "user", "content": "initial user request"}]
    if extra_user:
        messages.append({"role": "user", "content": extra_user})
    for call_id, tool, tool_input, output in items:
        messages.append({"role": "assistant", "content": [use(call_id, tool, **tool_input)]})
        messages.append({"role": "user", "content": [result(call_id, output)]})
    messages.append({"role": "assistant", "content": "finished"})
    return messages


def fake_ask(scores=None):
    scores = scores or {}

    def ask(state, questions):
        answers = {}
        for name in questions:
            call_id, kind = name.rsplit(":", 1)
            pair = scores.get(call_id, (0.5, 0.5))
            answers[name] = {"noul": pair[0] if kind == "call" else pair[1]}
        return {"answers": answers}

    return ask


def uses(messages):
    return {call.id: call for call in pair_calls(messages)}


def result_texts(messages):
    return {block["tool_use_id"]: block["content"]
            for message in messages if isinstance(message.get("content"), list)
            for block in message["content"]
            if isinstance(block, dict) and block.get("type") == "tool_result"}


def digest(compacted):
    """The digest message text, or "" when the compaction wrote none."""
    return next((message["content"] for message in compacted.messages
                 if isinstance(message.get("content"), str)
                 and message["content"].startswith("[Earlier work digest")), "")


def test_80_calls_split_into_recent_fresh_and_old_tiers():
    items = [(f"c{index:02}", "Bash", {"command": "echo " + "x" * 300}, "R" * 1_000)
             for index in range(80)]
    original = history(items)
    compacted = compact(
        original,
        Config(mode="budget", keep_recent=5, budgets_tokens={"command": 0},
               fresh_full_calls=60),
        fake_ask(),
    )
    inputs = uses(compacted.messages)
    outputs = result_texts(compacted.messages)
    text = digest(compacted)

    assert compacted.stats["old_tier_calls"] == 15
    assert compacted.stats["old_results_trimmed"] == 15
    assert compacted.stats["old_inputs_trimmed"] == 15
    # design change: an old call that is trimmed is removed as a pair and listed in the digest
    assert compacted.stats["digest_calls"] == 15
    assert "c00" not in inputs and "c14" not in inputs and "c00" not in outputs
    assert "- c00 Bash: echo " + "x" * 92 + "..." in text
    assert "- c14 Bash:" in text and "- c15 " not in text
    assert inputs["c15"].input["command"] == "echo " + "x" * 300
    assert outputs["c15"].startswith("R" * 280 + "\n" + "R" * 120)
    assert inputs["c79"].input["command"] == "echo " + "x" * 300
    assert outputs["c79"] == "R" * 1_000


def test_old_result_keeps_test_evidence_and_points_to_transcript():
    output = "A" * 500 + "\n2026-09-30 12:34:56\n346 passed\n" + "Z" * 500
    messages = history([("old-medium", "Bash", {"command": "echo result"}, output)])
    compacted = compact(
        messages,
        Config(mode="budget", keep_recent=0, fresh_calls=0,
               budgets_tokens={"command": 0}, pin_patterns=("NEVER_MATCH",)),
        fake_ask({"old-medium": (0.5, 0.5)}),
    )
    text = digest(compacted)

    # design change: the call is a digest entry; the test count keeps its timestamp
    assert uses(compacted.messages) == {}
    assert "- old-medium Bash: echo result" in text
    assert " 2026-09-30 12:34:56\n 346 passed" in text
    assert "A" * 100 not in text and "Z" * 40 not in text
    assert "search its id in the session transcript" in text
    assert compacted.stats["bands"]["medium"] == 1


def test_old_agent_report_gets_transcript_pointer_without_tool_recovery():
    output = "Agent report: " + "details " * 100
    compacted = compact(
        history([("old-agent", "Agent", {"description": "review"}, output)]),
        Config(mode="budget", keep_recent=0, fresh_calls=0),
        fake_ask({"old-agent": (0.5, 0.5)}),
    )

    text = digest(compacted)
    assert "- old-agent Agent: review" in text and "details" not in text
    assert "old-agent" not in uses(compacted.messages)
    assert len(json.dumps(compacted.messages)) < len(output)


def test_old_shell_inputs_trim_long_commands_but_keep_state_changes_whole():
    plain = "echo " + "x" * 445
    state_change = "git push origin main && gh pr merge 65" + " " * 250
    multi_line = "python run.py\n" + "x" * 300 + "\nbackground with ID: monitor123\n" + "z" * 250
    compacted = compact(
        history([
            ("plain", "Bash", {"command": plain}, "done"),
            ("push-merge", "Bash", {"command": state_change}, "done"),
            ("multi", "Bash", {"command": multi_line}, "done"),
        ]),
        Config(mode="budget", keep_recent=0, fresh_calls=0), fake_ask(),
    )
    text = digest(compacted)

    assert uses(compacted.messages) == {}
    assert "- plain Bash: " + plain[:97] + "..." in text and plain not in text
    assert "git push origin main && gh pr merge 65" in text      # state-change line, whole
    assert "- multi Bash: python run.py" in text
    assert " background with ID: monitor123" in text             # task-id line, whole
    assert "x" * 300 not in text and "z" * 250 not in text


def test_old_matching_read_and_shell_print_keep_disk_pointers(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    read_path = docs / "read.md"
    read_lines = [f"line {index} " + "r" * 25 for index in range(1, 51)]
    read_path.write_text("\n".join(read_lines), encoding="utf-8")
    print_path = docs / "print.md"
    print_text = "print output " + "p" * 1_000
    print_path.write_text(print_text, encoding="utf-8")
    messages = history([
        ("old-read", "Read", {"file_path": "docs/read.md"},
         "\n".join(f"{index}\t{line}" for index, line in enumerate(read_lines, 1))),
        ("old-print", "Bash", {"command": "cat docs/print.md"}, print_text),
    ])
    compacted = compact(
        messages,
        Config(mode="budget", keep_recent=0, fresh_calls=0, cwd=str(tmp_path),
               pin_paths=("docs/*.md",)), fake_ask(),
    )
    text = digest(compacted)

    # design change: a disk-verified pointer becomes a one-line `re-read` digest entry
    assert re.search(r"^- old-read Read: re-read docs/read\.md \(sha256 [0-9a-f]{12}\)$", text, re.M)
    assert re.search(r"^- old-print Bash: re-read docs/print\.md \(sha256 [0-9a-f]{12}\)$", text, re.M)
    assert uses(compacted.messages) == {}
    assert compacted.stats["reads_pointed"] == 1
    assert compacted.stats["shell_prints_pointed"] == 1


def test_old_write_uses_hash_pointer_while_old_edit_uses_transcript_pointer(tmp_path):
    matching = "W" * 500
    matching_path = tmp_path / "matching.md"
    matching_path.write_text(matching, encoding="utf-8")
    mismatch = "X" * 450
    mismatch_path = tmp_path / "mismatch.md"
    mismatch_path.write_text("different on disk", encoding="utf-8")
    edit_text = "E" * 500
    messages = history([
        ("matched-write", "Write", {"file_path": str(matching_path), "content": matching},
         "File updated successfully"),
        ("mismatched-write", "Write", {"file_path": str(mismatch_path), "content": mismatch},
         "File updated successfully"),
        ("old-edit", "Edit", {"file_path": "edit.md", "new_string": edit_text},
         "File updated successfully"),
    ])
    compacted = compact(
        messages,
        Config(mode="budget", keep_recent=0, fresh_calls=0, cwd=str(tmp_path)), fake_ask(),
    )
    compacted_uses = uses(compacted.messages)
    text = digest(compacted)

    assert re.search(r"^- matched-write Write: re-read .*matching\.md \(sha256 [0-9a-f]{12}\)$",
                     text, re.M)
    # a Write whose content is not on disk is not trimmed: it stays a whole pair
    assert compacted_uses["mismatched-write"].input["content"] == mismatch
    assert "matched-write" not in compacted_uses and "old-edit" not in compacted_uses
    assert "- old-edit Edit: edit.md" in text and "E" * 100 not in text


def test_old_protected_messages_commitments_and_user_text_stay_whole():
    send_body = "message " + "S" * 500
    agent_send_body = "follow-up " + "s" * 500
    commitment = "gh pr comment 65 --body '" + "C" * 500 + "'"
    message_output = "message_id: inbound-1\n" + "M" * 600
    inbound_body = "from inbox: " + "I" * 600
    original = history([
        ("send", "SendMessage", {"body": send_body}, "sent"),
        ("send-alias", "send_message", {"body": agent_send_body}, "sent"),
        ("commitment", "Bash", {"command": commitment}, "posted"),
        ("message-id", "Bash", {"command": "cat inbox/message.md"}, message_output),
        ("inbound-file", "Read", {"file_path": "inbox/message.md"}, inbound_body),
    ], extra_user="an older user message")
    compacted = compact(
        original,
        Config(mode="budget", keep_recent=0, fresh_calls=0,
               inbound_message_globs=("inbox/*.md",)), fake_ask(),
    )
    compacted_uses = uses(compacted.messages)
    outputs = result_texts(compacted.messages)

    assert compacted_uses["send"].input["body"] == send_body
    assert compacted_uses["send-alias"].input["body"] == agent_send_body
    assert compacted_uses["commitment"].input["command"] == commitment
    assert outputs["message-id"] == message_output
    assert outputs["inbound-file"] == inbound_body
    assert "an older user message" in [message.get("content") for message in compacted.messages]


def test_quoted_reads_and_high_old_unrecoverable_results_can_stay_whole():
    high = "H" * 800
    quote = "This exact source sentence is copied into a commitment."
    messages = history([
        ("high", "Bash", {"cwd": "no command pointer"}, high),
        ("quoted-read", "Read", {"file_path": "quoted.md"}, f"1\t{quote}"),
        ("quote", "Bash", {"command": f'gh pr comment 65 --body "{quote}"'}, "used"),
    ])
    compacted = compact(
        messages,
        Config(mode="budget", keep_recent=0, fresh_calls=0,
               budgets_tokens={"command": 1_000, "read": 1_000}),
        fake_ask({"high": (0.9, 0.9), "quoted-read": (0.5, 0.5), "quote": (0.5, 0.5)}),
    )

    outputs = result_texts(compacted.messages)
    assert outputs["high"] == high
    assert outputs["quoted-read"] == f"1\t{quote}"
    assert compacted.decisions[0].action == "keep"


def test_old_transforms_never_grow_and_classic_output_is_unchanged():
    short_history = history([("short", "Bash", {"command": "echo " + "x" * 196}, "ok")])
    compacted = compact(
        short_history,
        Config(mode="budget", keep_recent=0, fresh_calls=0), fake_ask(),
    )
    assert len(str(compacted.messages)) <= len(str(short_history))
    assert uses(compacted.messages)["short"].input["command"] == "echo " + "x" * 196

    classic_history = history([("classic", "Bash", {"command": "echo " + "x" * 1_000}, "result")])
    classic = compact(classic_history, Config(mode="classic", keep_recent=0),
                      fake_ask({"classic": (0.9, 0.9)}))
    assert classic.messages == classic_history
    assert json.dumps(classic.messages) == json.dumps(classic_history)
    assert "old_tier_calls" not in classic.stats


def _old_first_history():
    return history([(f"c{index:02}", "Bash", {"command": "echo " + "x" * 300}, "R" * 1_000)
                    for index in range(30)])


def test_aged_fresh_calls_get_old_tier_treatment_but_newest_stay_fresh():
    config = Config(mode="budget", keep_recent=2, fresh_calls=60, fresh_full_calls=10,
                    budgets_tokens={"command": 0})
    compacted = compact(_old_first_history(), config, fake_ask())
    inputs = uses(compacted.messages)
    outputs = result_texts(compacted.messages)
    text = digest(compacted)

    # 30 calls: 2 recent, 10 fresh-full, 18 aged (medium-ranked) become old tier: digest entries
    assert compacted.stats["old_tier_calls"] == 18
    assert compacted.stats["digest_calls"] == 18
    assert "- c00 Bash:" in text and "- c17 Bash:" in text and "- c18 " not in text
    assert "c00" not in inputs and "c17" not in inputs
    # the newest fresh calls keep the fresh 70/30 window and their untouched command
    assert 'search "c18"' not in outputs["c18"]
    assert outputs["c18"].startswith("R" * 280)
    assert inputs["c18"].input["command"] == "echo " + "x" * 300
    assert outputs["c29"] == "R" * 1_000


def test_aged_fresh_call_ranked_high_keeps_fresh_treatment():
    config = Config(mode="budget", keep_recent=2, fresh_calls=60, fresh_full_calls=10,
                    budgets_tokens={"command": 0})
    compacted = compact(_old_first_history(), config, fake_ask({"c05": (0.9, 0.9)}))
    outputs = result_texts(compacted.messages)
    text = digest(compacted)

    assert "c05" in outputs and 'search "c05"' not in outputs["c05"]  # high band: not old tier
    assert "- c05 " not in text and "- c04 Bash:" in text


def test_aged_fresh_pinned_calls_keep_pin_rules():
    items = [(f"c{index:02}", "Bash", {"command": "echo " + "x" * 300},
              ("MERGE decision\n" + "R" * 1_000) if index == 3 else "R" * 1_000)
             for index in range(30)]
    config = Config(mode="budget", keep_recent=2, fresh_calls=60, fresh_full_calls=10,
                    pin_patterns=(r"\bMERGE\b",), budgets_tokens={"command": 0})
    compacted = compact(history(items), config, fake_ask())

    assert "MERGE decision" in result_texts(compacted.messages)["c03"]
    assert not any(d.reason == "old tier transcript pointer"
                   for d in compacted.decisions if d.call_id == "c03")


def test_fresh_full_calls_at_or_above_fresh_calls_matches_old_behaviour():
    config = Config(mode="budget", keep_recent=2, fresh_calls=10, fresh_full_calls=10,
                    budgets_tokens={"command": 0})
    compacted = compact(_old_first_history(), config, fake_ask())
    assert compacted.stats["old_tier_calls"] == 18


def test_old_window_and_first_line_are_configurable_and_never_grow():
    output = "A" * 500 + "\n" + "Z" * 500
    command = "echo " + "y" * 400
    config = Config(mode="budget", keep_recent=0, fresh_calls=0, old_head_chars=30,
                    old_tail_chars=10, old_first_line_chars=50, pin_patterns=("NEVER_MATCH",),
                    budgets_tokens={"command": 0})
    original = history([("k", "Bash", {"command": command}, output)])
    compacted = compact(original, config, fake_ask())
    assert "- k Bash: " + command[:47] + "..." in digest(compacted)
    assert len(json.dumps(compacted.messages)) < len(json.dumps(original))


def test_old_command_only_trimmed_when_it_saves_enough():
    command = "echo " + "x" * 196   # 201 chars: a pointer would save under 100 chars
    compacted = compact(history([("s", "Bash", {"command": command}, "ok")]),
                        Config(mode="budget", keep_recent=0, fresh_calls=0), fake_ask())
    assert uses(compacted.messages)["s"].input["command"] == command


def test_cached_glob_matching_keeps_pin_and_unpin_results_stable():
    from jev_compaction.core import _line_matches_pinned_path, _path_pin_reason
    config = Config(pin_paths=("docs/*.md", "*charge*"), unpin_paths=("docs/skip.md",))
    for _ in range(2):  # second pass is served from the cache
        assert _path_pin_reason({"command": "cat docs/a.md"}, config) == "pinned path: docs/*.md"
        assert _path_pin_reason({"command": "cat docs/skip.md"}, config) is None
        assert _line_matches_pinned_path("echo charge_rate", config)
        assert not _line_matches_pinned_path("echo other", config)


def test_old_read_scored_above_keep_line_stays_whole_and_neutral_score_is_trimmed():
    text = "Rule 2: fuel surcharge rounds half-up.\n" + "detail line\n" * 300
    items = [("hi", "Read", {"file_path": "docs/no_such_file_anywhere.md"}, text),
             ("mid", "Read", {"file_path": "docs/no_such_file_two.md"}, text)]
    compacted = compact(history(items), Config(mode="budget", keep_recent=0, fresh_calls=0),
                        fake_ask({"hi": (0.6, 0.1), "mid": (0.5, 0.1)}))
    outputs = result_texts(compacted.messages)
    reasons = {d.call_id: (d.action, d.reason) for d in compacted.decisions}

    assert outputs["hi"] == text
    assert reasons["hi"] == ("keep", "old tier: whole read (scored above keep line)")
    assert "mid" not in outputs                       # the neutral read is a digest entry now
    assert "- mid Read: docs/no_such_file_two.md" in digest(compacted)
    assert reasons["mid"][0] == "truncate"


def test_old_result_the_window_cannot_shrink_is_kept_not_truncated():
    short = "ok " * 40   # 120 chars: the head+tail window plus pointer would be longer
    compacted = compact(history([("n", "Bash", {"command": "echo hi"}, short)]),
                        Config(mode="budget", keep_recent=0, fresh_calls=0), fake_ask())
    decision = compacted.decisions[0]

    assert result_texts(compacted.messages)["n"] == short
    assert (decision.action, decision.reason) == ("keep", "old tier: nothing to trim")


def test_old_result_that_shrinks_is_still_truncated():
    body = "line\n" * 150
    compacted = compact(history([("t", "Bash", {"command": "echo hi"}, body)]),
                        Config(mode="budget", keep_recent=0, fresh_calls=0), fake_ask())
    assert compacted.decisions[0].action == "truncate"
    assert compacted.decisions[0].reason == "old tier transcript pointer"
