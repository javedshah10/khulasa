"""Contract tests for jev_compaction.core. Written by the architect; implementers must not edit."""
import copy
import json

import pytest

from jev_compaction.core import (
    CompactionFailed, Config, Decision, audit_lines, build_state, compact, decide, pair_calls,
    pin_reason, rebuild, score_calls,
)


def use(cid, name="Read", **inp):
    return {"type": "tool_use", "id": cid, "name": name, "input": inp}


def res(cid, content, is_error=False):
    block = {"type": "tool_result", "tool_use_id": cid, "content": content}
    if is_error:
        block["is_error"] = True
    return block


def history(n, big=2000):
    """n read calls, each with a `big`-char result, between user and assistant text."""
    msgs = [{"role": "user", "content": "start"}]
    for i in range(n):
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": f"step {i}"},
                                                      use(f"c{i}", file_path=f"src/m{i}.py")]})
        msgs.append({"role": "user", "content": [res(f"c{i}", "x" * big)]})
    msgs.append({"role": "assistant", "content": "done"})
    return msgs


def fake_ask(scores, log=None):
    """scores: {call_id: (call_p, result_p)}; unknown ids score (0.0, 0.0)."""
    def ask(state, questions):
        if log is not None:
            log.append((state, dict(questions)))
        answers = {}
        for name in questions:
            cid, kind = name.rsplit(":", 1)
            c, r = scores.get(cid, (0.0, 0.0))
            answers[name] = {"noul": c if kind == "call" else r}
        return {"answers": answers}
    return ask


# --- pairing -------------------------------------------------------------------------------------

def test_pair_calls_joins_results_and_flattens_blocks():
    msgs = [
        {"role": "assistant", "content": [use("a", command="ls"), use("b")]},
        {"role": "user", "content": [res("a", [{"type": "text", "text": "one"},
                                               {"type": "text", "text": "two"}]),
                                     res("b", "boom", is_error=True)]},
        {"role": "assistant", "content": [use("c")]},
    ]
    calls = pair_calls(msgs)
    assert [c.id for c in calls] == ["a", "b", "c"]
    assert [c.index for c in calls] == [0, 1, 2]
    assert calls[0].result == "one\ntwo" and calls[0].input == {"command": "ls"}
    assert calls[1].is_error is True and calls[1].result == "boom"
    assert calls[2].result is None


# --- pinning -------------------------------------------------------------------------------------

def test_pin_backslash_path_matches_relative_glob():
    cfg = Config(pin_paths=("migrations/*.sql",), pin_patterns=())
    call = pair_calls([{"role": "assistant", "content": [
        use("a", file_path=r"\workspace\example\migrations\0007_roles.sql")]}])[0]
    assert pin_reason(call, cfg) == "pinned path: migrations/*.sql"


def test_pin_path_found_inside_a_shell_command_and_nested_input():
    cfg = Config(pin_paths=("backend/app/auth/**",), pin_patterns=())
    bash = pair_calls([{"role": "assistant", "content": [
        use("a", "Bash", command='cat "backend/app/auth/jwt.py" | head')]}])[0]
    nested = pair_calls([{"role": "assistant", "content": [
        use("b", "Multi", edits=[{"path": "backend/app/auth/x.py"}])]}])[0]
    assert pin_reason(bash, cfg) == "pinned path: backend/app/auth/**"
    assert pin_reason(nested, cfg) == "pinned path: backend/app/auth/**"


def test_unrelated_call_is_not_pinned():
    cfg = Config(pin_paths=("backend/migrations/*.sql",))
    call = pair_calls([{"role": "assistant", "content": [use("a", file_path="src/ui/button.js")]},
                       {"role": "user", "content": [res("a", "export default Button")]}])[0]
    assert pin_reason(call, cfg) is None


@pytest.mark.parametrize("inp,result", [
    ({"command": "DISCORD_BOT_TOKEN=$DISCORD_BOT_TOKEN python watch.py"}, "started"),
    ({"command": "pytest -q"}, "618 passed in 41.2s"),
    ({"command": "gh pr view 42"}, "PR #42 head 9f3c2ab1 open"),
])
def test_exact_values_are_pinned_by_default(inp, result):
    call = pair_calls([{"role": "assistant", "content": [use("a", "Bash", **inp)]},
                       {"role": "user", "content": [res("a", result)]}])[0]
    assert pin_reason(call, Config()).startswith("pinned value: ")


# --- state ---------------------------------------------------------------------------------------

def test_state_is_ordered_and_large_results_become_notes():
    msgs = [{"role": "user", "content": "go"},
            {"role": "assistant", "content": [use("a", file_path="f.py"), use("b")]},
            {"role": "user", "content": [res("a", "y" * 4200), res("b", "short"),
                                         res("c", "z" * 900, is_error=True)]}]
    msgs[1]["content"].append(use("c"))
    state = build_state(msgs, Config())
    assert state[0] == {"role": "user", "text": "go"}
    assert state[1] == {"call_id": "a", "tool": "Read", "input": {"file_path": "f.py"}}
    results = {e["result_of"]: e["result"] for e in state if "result_of" in e}
    assert results == {"a": "ok, 4,200 chars omitted", "b": "short",
                       "c": "error, 900 chars omitted"}


def test_state_is_clipped_to_fit_and_refuses_when_it_cannot():
    msgs = [{"role": "user", "content": "q" * 30_000},
            {"role": "assistant", "content": [use("a", command="w" * 30_000)]}]
    state = build_state(msgs, Config(max_state_chars=10_000))
    assert len(json.dumps(state)) <= 10_000
    assert state[0]["text"].endswith("...") and state[1]["input"]["command"].endswith("...")
    with pytest.raises(CompactionFailed):
        build_state(msgs, Config(max_state_chars=20))


# --- decide --------------------------------------------------------------------------------------

@pytest.mark.parametrize("call_p,result_p,expected", [
    (0.0, 0.90, ("keep", "scored")),
    (0.0, 0.50, ("keep", "scored")),
    (0.0, 0.40, ("keep", "borderline")),
    (0.80, 0.10, ("truncate", "scored")),
    (0.40, 0.10, ("truncate", "borderline")),
    (0.20, 0.20, ("drop", "scored")),
])
def test_decide(call_p, result_p, expected):
    assert decide(call_p, result_p, Config()) == expected


# --- scoring -------------------------------------------------------------------------------------

def test_score_calls_batches_and_resends_full_state():
    calls = pair_calls(history(3))
    log = []
    got = score_calls(["S"], calls, fake_ask({"c1": (0.3, 0.9)}, log), Config(max_calls_per_request=2))
    assert got == {"c0": (0.0, 0.0), "c1": (0.3, 0.9), "c2": (0.0, 0.0)}
    assert len(log) == 2 and all(state == ["S"] for state, _ in log)
    assert set(log[0][1]) == {"c0:call", "c0:result", "c1:call", "c1:result"}
    assert all(q["type"] == "noul" and "c0" in q["instructions"]
               for name, q in log[0][1].items() if name.startswith("c0"))


def test_score_calls_skips_jev_when_nothing_to_score():
    def ask(state, questions):
        raise AssertionError("ask must not be called")
    assert score_calls([], [], ask, Config()) == {}


@pytest.mark.parametrize("bad", ["raise", "missing", "range", "type"])
def test_score_calls_failure_means_fallback(bad):
    calls = pair_calls(history(1))

    def ask(state, questions):
        if bad == "raise":
            raise TimeoutError("jev timed out")
        if bad == "missing":
            return {"answers": {"c0:call": {"noul": 0.5}}}
        value = 1.7 if bad == "range" else "high"
        return {"answers": {name: {"noul": value} for name in questions}}
    with pytest.raises(CompactionFailed):
        score_calls([], calls, ask, Config())


# --- rebuild -------------------------------------------------------------------------------------

def test_rebuild_drops_pairs_truncates_and_merges_roles():
    msgs = history(3)
    before = copy.deepcopy(msgs)
    decisions = {"c0": Decision("c0", "Read", "drop", "scored"),
                 "c1": Decision("c1", "Read", "truncate", "scored"),
                 "c2": Decision("c2", "Read", "keep", "scored")}
    out = rebuild(msgs, decisions, Config(truncate_head_chars=10))
    assert msgs == before, "input must not be mutated"
    blocks = [b for m in out if isinstance(m["content"], list) for b in m["content"]]
    ids = [b.get("id") or b.get("tool_use_id") for b in blocks if b["type"] != "text"]
    assert "c0" not in ids and ids.count("c1") == 2 and ids.count("c2") == 2
    c1 = next(b for b in blocks if b.get("tool_use_id") == "c1")
    assert c1["content"] == ("x" * 10 + "\n[compacted: 1,990 chars omitted; "
                             "re-read src/m1.py for the full text]")
    c2 = next(b for b in blocks if b.get("tool_use_id") == "c2")
    assert c2["content"] == "x" * 2000
    roles = [m["role"] for m in out]
    assert all(a != b for a, b in zip(roles, roles[1:])), roles
    # c0's assistant turn kept its text, so "start" and "step 0" survive in order
    assert out[0]["role"] == "user" and "step 0" in json.dumps(out[1])


def test_rebuild_never_leaves_an_orphan_result():
    msgs = history(4)
    decisions = {f"c{i}": Decision(f"c{i}", "Read", "drop", "scored") for i in range(4)}
    out = rebuild(msgs, decisions, Config())
    text = json.dumps(out)
    assert "tool_result" not in text and "tool_use" not in text
    assert all(m["content"] for m in out)


# --- end to end ----------------------------------------------------------------------------------

def test_compact_pins_buried_critical_file_and_keeps_recent():
    msgs = history(12)
    msgs[9]["content"][1] = use("c4", file_path=r"\workspace\example\docs\api\schema.md")
    msgs[3]["content"][1] = use("c1", "Bash", command="make report")  # a Read would be kept whole
    cfg = Config(pin_paths=("docs/api/*.md",), keep_recent=3)
    log = []
    result = compact(msgs, cfg, fake_ask({"c1": (0.9, 0.1), "c2": (0.1, 0.8)}, log))
    by_id = {d.call_id: d for d in result.decisions}
    asked = {name.rsplit(":", 1)[0] for _, qs in log for name in qs}
    assert "c4" not in asked and not asked & {"c9", "c10", "c11"}
    assert by_id["c4"].action == "keep" and by_id["c4"].reason.startswith("pinned path")
    assert by_id["c11"].reason == "recent"
    assert by_id["c1"].action == "truncate" and by_id["c2"].action == "keep"
    assert by_id["c0"].action == "drop" and by_id["c0"].result_p == 0.0
    assert [d.call_id for d in result.decisions] == [f"c{i}" for i in range(12)]
    s = result.stats
    assert (s["calls"], s["pinned"], s["scored"]) == (12, 1, 8)
    assert s["kept"] + s["truncated"] + s["dropped"] == 12
    assert s["chars_after"] < s["chars_before"] == len(json.dumps(msgs))


def test_compact_keeps_an_unpaired_call_and_never_asks_about_it():
    msgs = history(8)
    msgs.insert(3, {"role": "assistant", "content": [use("pending")]})
    log = []
    result = compact(msgs, Config(keep_recent=0), fake_ask({}, log))
    assert not any(name.startswith("pending:") for _, qs in log for name in qs)
    d = next(d for d in result.decisions if d.call_id == "pending")
    assert (d.action, d.reason) == ("keep", "unpaired")


def test_compact_raises_on_jev_failure_so_caller_falls_back():
    def ask(state, questions):
        raise RuntimeError("HTTP 400")
    with pytest.raises(CompactionFailed):
        compact(history(10), Config(), ask)


def test_audit_lines_row_per_decision():
    text = audit_lines([Decision("c0", "Read", "drop", "scored", 0.12, 0.05),
                        Decision("c4", "Read", "keep", "pinned path: docs/*.md")])
    assert "| c0 | Read | drop | 0.12 | 0.05 | scored |" in text
    assert "| c4 | Read | keep | - | - | pinned path: docs/*.md |" in text


# --- review-fix regression tests -----------------------------------------------------------------

def test_state_is_not_clipped_when_it_already_fits():
    msgs = [{"role": "user", "content": "q" * 3000}]
    assert build_state(msgs, Config())[0]["text"] == "q" * 3000


def test_pin_path_given_as_a_flag_value():
    cfg = Config(pin_paths=("backend/migrations/*.sql",), pin_patterns=())
    call = pair_calls([{"role": "assistant", "content": [
        use("a", "Bash", command="psql --file=backend/migrations/0009_x.sql")]}])[0]
    assert pin_reason(call, cfg) == "pinned path: backend/migrations/*.sql"


def test_questions_are_self_contained_and_follow_the_spec():
    # Jev never sees question ids (docs.typesafe.ai), so the text must carry the id and tool,
    # and the result question must carry the spec's test: would re-running the tool do?
    log = []
    score_calls([], pair_calls(history(1)), fake_ask({}, log), Config())
    qs = log[0][1]
    assert "`c0`" in qs["c0:call"]["instructions"] and "Read" in qs["c0:call"]["instructions"]
    assert "`c0`" in qs["c0:result"]["instructions"]
    assert "re-run" in qs["c0:result"]["instructions"]


# --- whole reads and the truncation marker ---------------------------------------------------------

def test_default_keep_whole_tools():
    assert Config().keep_whole_tools == ("Read", "NotebookRead", "WebFetch")


def test_truncate_of_a_read_becomes_keep_whole_read_but_other_tools_still_truncate():
    msgs = history(8)
    msgs[3]["content"][1] = use("c1", "Bash", command="make report")
    log = []
    scores = {"c0": (0.9, 0.1), "c1": (0.9, 0.1), "c2": (0.4, 0.1), "c3": (0.1, 0.1)}
    result = compact(msgs, Config(keep_recent=2), fake_ask(scores, log))
    by_id = {d.call_id: d for d in result.decisions}
    assert (by_id["c0"].action, by_id["c0"].reason) == ("keep", "whole read")   # Read, truncate scored
    assert by_id["c1"].action == "truncate"                                      # Bash unchanged
    assert (by_id["c2"].action, by_id["c2"].reason) == ("keep", "whole read")   # borderline truncate
    assert by_id["c3"].action == "drop"                                          # drops unchanged
    assert (by_id["c0"].call_p, by_id["c0"].result_p) == (0.9, 0.1)
    kept_text = json.dumps(result.messages)
    assert "x" * 2000 in kept_text
    assert result.stats["truncated"] == 1 and result.stats["dropped"] >= 1


@pytest.mark.parametrize("tool", ["NotebookRead", "WebFetch"])
def test_other_whole_read_tools(tool):
    msgs = history(4)
    msgs[1]["content"][1] = use("c0", tool, file_path="a.ipynb")
    result = compact(msgs, Config(keep_recent=1), fake_ask({"c0": (0.9, 0.1)}))
    assert result.decisions[0].reason == "whole read"


def test_keep_whole_tools_can_be_emptied():
    result = compact(history(4), Config(keep_recent=1, keep_whole_tools=()),
                     fake_ask({"c0": (0.9, 0.1)}))
    assert result.decisions[0].action == "truncate"


def _truncated_marker(name, inp, chars=2000):
    msgs = [{"role": "user", "content": "go"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": name, "input": inp}]},
            {"role": "user", "content": [res("t", "y" * chars)]}]
    out = rebuild(msgs, {"t": Decision("t", name, "truncate", "scored")}, Config(truncate_head_chars=10))
    return next(b for m in out if isinstance(m["content"], list) for b in m["content"]
                if b.get("tool_use_id") == "t")["content"]


def test_marker_says_how_much_was_cut_and_how_to_get_it_back():
    assert _truncated_marker("Bash", {"command": "pytest -q tests/"}) == (
        "y" * 10 + "\n[compacted: 1,990 chars omitted; re-run `pytest -q tests/` for the full text]")
    assert _truncated_marker("Read", {"file_path": "C:/projects/a b/c.py"}) == (
        "y" * 10 + "\n[compacted: 1,990 chars omitted; re-read C:/projects/a b/c.py for the full text]")


def test_marker_without_path_or_command_still_reports_the_count():
    assert _truncated_marker("Task", {"prompt": "x"}) == "y" * 10 + "\n[compacted: 1,990 chars omitted]"


def test_marker_flattens_and_clips_a_long_command():
    marker = _truncated_marker("Bash", {"command": "echo 1\n" + "a" * 500})
    assert "\n[compacted: 1,990 chars omitted; re-run `echo 1 a" in marker
    assert marker.count("\n") == 1 and len(marker) < 10 + 320


def test_default_noise_floor():
    assert Config().whole_read_floor == 0.25


def test_drop_at_or_above_the_noise_floor_becomes_truncate_for_every_tool():
    msgs = history(8)
    msgs[5]["content"][1] = use("c2", "Bash", command="make report")
    msgs[7]["content"][1] = use("c3", "Edit", file_path="src/a.py")
    scores = {"c0": (0.30, 0.1), "c1": (0.25, 0.1), "c2": (0.30, 0.1), "c3": (0.26, 0.1),
              "c4": (0.24, 0.1), "c5": (0.0, 0.0)}
    result = compact(msgs, Config(keep_recent=2), fake_ask(scores))
    by_id = {d.call_id: d for d in result.decisions}
    for cid in ("c0", "c1", "c2", "c3"):    # Read, Read at the boundary, Bash, Edit
        assert (by_id[cid].action, by_id[cid].reason) == ("truncate", "noise margin"), cid
    assert by_id["c4"].action == "drop" and by_id["c5"].action == "drop"   # below the floor
    assert (by_id["c0"].call_p, by_id["c0"].result_p) == (0.30, 0.1)
    text = json.dumps(result.messages)
    assert '"id": "c2"' in text and '"id": "c4"' not in text   # the call survives, the drop is gone
    assert result.stats["truncated"] >= 4


def test_noise_margin_truncate_keeps_call_head_and_recovery_marker():
    msgs = history(4)
    msgs[1]["content"][1] = use("c0", "Bash", command="make report")
    result = compact(msgs, Config(keep_recent=1), fake_ask({"c0": (0.30, 0.1)}))
    block = next(b for m in result.messages if isinstance(m["content"], list) for b in m["content"]
                 if b.get("tool_use_id") == "c0")
    assert block["content"] == ("x" * 400 + "\n[compacted: 1,600 chars omitted; "
                                "re-run `make report` for the full text]")


def test_read_truncate_stays_keep_whole_read_and_read_drop_is_not_upgraded_to_keep():
    scores = {"c0": (0.9, 0.1), "c1": (0.30, 0.1)}
    result = compact(history(5), Config(keep_recent=1), fake_ask(scores))
    by_id = {d.call_id: d for d in result.decisions}
    assert (by_id["c0"].action, by_id["c0"].reason) == ("keep", "whole read")
    assert (by_id["c1"].action, by_id["c1"].reason) == ("truncate", "noise margin")


def test_noise_floor_is_configurable():
    result = compact(history(4), Config(keep_recent=1, whole_read_floor=0.4),
                     fake_ask({"c0": (0.30, 0.1)}))
    assert result.decisions[0].action == "drop"


# --- value pins keep matching lines, not the whole output --------------------------------------------

from jev_compaction.core import DEFAULT_VALUE_PATTERNS  # noqa: E402

PIN_REASON = "pinned value (lines kept)"


def _calls_history(*items):
    """items: (tool, input, result) oldest first, followed by 6 filler Reads so none is recent."""
    items = list(items) + [("Read", {"file_path": f"src/f{i}.py"}, "z" * 600) for i in range(6)]
    msgs = [{"role": "user", "content": "go"}]
    for i, (tool, inp, result) in enumerate(items):
        msgs.append({"role": "assistant", "content": [use(f"p{i}", tool, **inp)]})
        msgs.append({"role": "user", "content": [res(f"p{i}", result)]})
    msgs.append({"role": "assistant", "content": "done"})
    return msgs


def _run(msgs, config=None):
    asked = []
    result = compact(msgs, config or Config(keep_recent=2), fake_ask({}, asked))
    sent = {name.rsplit(":", 1)[0] for _, qs in asked for name in qs}
    by_id = {d.call_id: d for d in result.decisions}
    content = {b["tool_use_id"]: b["content"] for m in result.messages if isinstance(m["content"], list)
               for b in m["content"] if b.get("type") == "tool_result"}
    return by_id, content, sent, result


def _pytest_log():
    lines = [f"tests/test_mod{i}.py {'.' * 20}" for i in range(60)]
    lines.insert(40, "PR #56 head 0e63b46 merged")
    lines.append("61 passed in 4.12s")
    return "\n".join(lines)


def test_pytest_log_keeps_head_and_the_count_and_pr_lines():
    log = _pytest_log()
    by_id, content, sent, result = _run(_calls_history(("Bash", {"command": "pytest -q"}, log)))
    assert (by_id["p0"].action, by_id["p0"].reason) == ("truncate", PIN_REASON)
    assert "p0" not in sent                                    # pinned calls never go to Jev
    out = content["p0"]
    assert out.startswith(log[:400])
    assert "PR #56 head 0e63b46 merged" in out and "61 passed in 4.12s" in out
    assert "tests/test_mod30.py" not in out
    omitted = len(log) - 400 - len("PR #56 head 0e63b46 merged") - len("61 passed in 4.12s")
    assert out.endswith(f"[compacted: {omitted:,} chars omitted; kept head and 2 matching lines; "
                        "re-run `pytest -q` for the full text]")
    assert result.stats["pinned"] >= 1 and result.stats["truncated"] >= 1


def _board(count):
    return "\n".join(f'  {{"id": "PVTI_l{i:06d}xxxxxxxxxxxxxxxxxxxx", "status": "Backlog"}},'
                     if i % 2 == 0 else f'  {{"title": "card {i}", "assignee": "a teammate"}},'
                     for i in range(count))


def test_board_dump_keeps_pvti_lines_up_to_the_cap():
    patterns = DEFAULT_VALUE_PATTERNS + (r"\bPVT(?:I|SSF)?_[A-Za-z0-9_-]+",)
    board = _board(400)
    cfg = Config(keep_recent=2, pin_patterns=patterns)
    by_id, content, sent, _ = _run(_calls_history(("Bash", {"command": "gh project item-list 7"}, board)), cfg)
    out = content["p0"]
    assert by_id["p0"].reason == PIN_REASON and "p0" not in sent
    kept = [line for line in out[400:].split("\n") if "PVTI_l" in line]
    assert 40 < len(kept) < 200
    assert sum(len(line) for line in kept) <= cfg.pinned_lines_max_chars
    assert "card 3" not in out[out.index("\n", 300):]          # non matching lines are not kept
    import re
    marker = re.search(r"kept head and (\d+) matching lines \((\d+) more matching lines omitted\)", out)
    assert marker and int(marker.group(2)) > 0
    assert int(marker.group(1)) + int(marker.group(2)) >= 190   # every PVTI line is either kept or counted


def test_pinned_lines_cap_is_configurable_and_reports_the_rest():
    cfg = Config(keep_recent=2, pinned_lines_max_chars=30)      # room for the 26 char PR line only
    _, content, _, _ = _run(_calls_history(("Bash", {"command": "pytest"}, _pytest_log())), cfg)
    out = content["p0"]
    assert "PR #56 head 0e63b46 merged" in out and "61 passed in 4.12s" not in out
    assert "kept head and 1 matching lines (1 more matching lines omitted); re-run `pytest`" in out


def test_path_pin_stays_whole():
    big = "\n".join(f"column_{i} text not null" for i in range(300))
    cfg = Config(keep_recent=2, pin_paths=("docs/ERD.md",))
    by_id, content, sent, _ = _run(_calls_history(("Bash", {"command": "cat docs/ERD.md"}, big)), cfg)
    assert by_id["p0"].action == "keep" and by_id["p0"].reason.startswith("pinned path")
    assert content["p0"] == big and "p0" not in sent


def test_value_pinned_read_stays_whole():
    log = _pytest_log()
    by_id, content, _, _ = _run(_calls_history(("Read", {"file_path": "logs/last_run.txt"}, log)))
    assert by_id["p0"].action == "keep" and by_id["p0"].reason.startswith("pinned value")
    assert content["p0"] == log


def test_short_value_pinned_result_stays_whole():
    by_id, content, _, _ = _run(_calls_history(("Bash", {"command": "pytest -q"}, "61 passed in 4.12s")))
    assert by_id["p0"].action == "keep" and content["p0"] == "61 passed in 4.12s"


def test_multi_line_pattern_matches_are_kept():
    text = "\n".join(["noise line %d" % i for i in range(50)]
                     + ["GATE 3 passed for release", "   ok  step one", "   FLAG step two", "BEGIN block", "END block"]
                     + ["more noise %d" % i for i in range(50)])
    cfg = Config(keep_recent=2, pin_patterns=(r"(?m)^GATE ", r"(?m)^\s+(?:ok|FLAG)\s", r"BEGIN block\nEND block"))
    _, content, _, _ = _run(_calls_history(("Bash", {"command": "./gate.sh"}, text)), cfg)
    out = content["p0"]
    for line in ("GATE 3 passed for release", "   ok  step one", "   FLAG step two", "BEGIN block", "END block"):
        assert line in out, line
    assert "noise line 30" not in out and "more noise 10" not in out
    assert "kept head and 5 matching lines" in out


def test_matching_lines_are_ordered_deduplicated_and_never_repeat_the_head():
    lines = ["61 passed head line"] + ["noise %d" % i for i in range(60)] + ["PR #7 abc1234 first", "9 failed tail"]
    text = "\n".join(lines)
    cfg = Config(keep_recent=2, pin_patterns=(r"\b\d+ (?:passed|failed)\b", r"PR #\d+", r"abc1234"))
    _, content, _, _ = _run(_calls_history(("Bash", {"command": "t"}, text)), cfg)
    out = content["p0"]
    assert out.count("61 passed head line") == 1                  # in the head already
    assert out.count("PR #7 abc1234 first") == 1                  # matches two patterns, kept once
    assert out.index("PR #7 abc1234 first") < out.index("9 failed tail")
    assert "kept head and 2 matching lines" in out


def test_value_pinned_result_with_no_recovery_pointer_is_kept_whole():
    text = "x" * 500 + "\n61 passed\n" + "y" * 500
    by_id, content, _, _ = _run(_calls_history(("Task", {"prompt": "run it"}, text)))
    assert by_id["p0"].action == "keep" and by_id["p0"].reason.startswith("pinned value")
    assert content["p0"] == text


def test_reread_hint_for_a_file_path_input():
    text = "x" * 500 + "\n61 passed\n" + "y" * 500
    _, content, _, _ = _run(_calls_history(("Grep", {"file_path": "logs/a.txt"}, text)))
    assert content["p0"].endswith("re-read logs/a.txt for the full text]")


# --- trimming written content in old Write/Edit inputs ---------------------------------------------

TRIM_REASON = "written content trimmed"
TRIM_CWD = "C:/projects/proj"
OKW = "The file has been updated successfully"
MARK = "[compacted: {n:,} chars of written content omitted; the file is on disk \u2014 re-read {path}]"


def _trim_run(items, scores=None, config=None):
    msgs = _calls_history(*items)
    scores = {"p0": (0.9, 0.9), **(scores or {})}
    result = compact(msgs, config or Config(keep_recent=2, cwd=TRIM_CWD), fake_ask(scores))
    uses = {b["id"]: b for m in result.messages if isinstance(m["content"], list)
            for b in m["content"] if b.get("type") == "tool_use"}
    return {d.call_id: d for d in result.decisions}, uses, result


BIG = "def f(x):\n    return x + 1\n" * 100     # 2,600 chars


def test_old_write_content_is_trimmed_to_head_plus_marker_and_id_stays():
    by_id, uses, result = _trim_run([("Write", {"file_path": "app/a.py", "content": BIG}, OKW)])
    assert (by_id["p0"].action, by_id["p0"].reason) == ("keep", TRIM_REASON)
    assert (by_id["p0"].call_p, by_id["p0"].result_p) == (0.9, 0.9)     # scores stay in the log
    use_block = uses["p0"]
    assert use_block["id"] == "p0" and use_block["name"] == "Write"      # id and name unchanged
    assert set(use_block["input"]) == {"file_path", "content"}           # same keys
    assert use_block["input"]["file_path"] == "app/a.py"
    assert use_block["input"]["content"] == BIG[:400] + MARK.format(n=len(BIG) - 400, path="app/a.py")
    assert result.stats["trimmed"] == 1
    assert result.stats["chars_after"] < result.stats["chars_before"]


def test_multiedit_nested_fields_are_trimmed_and_short_fields_stay_exact():
    edits = [{"old_string": "a" * 900, "new_string": "b" * 700, "replace_all": False},
             {"old_string": "short", "new_string": "tiny"}]
    _, uses, _ = _trim_run([("MultiEdit", {"file_path": "app/m.py", "edits": edits}, OKW)])
    got = uses["p0"]["input"]
    assert got["file_path"] == "app/m.py" and len(got["edits"]) == 2
    assert got["edits"][0]["old_string"] == "a" * 400 + MARK.format(n=500, path="app/m.py")
    assert got["edits"][0]["new_string"] == "b" * 400 + MARK.format(n=300, path="app/m.py")
    assert got["edits"][0]["replace_all"] is False
    assert got["edits"][1] == {"old_string": "short", "new_string": "tiny"}


def test_edit_strings_at_or_under_the_head_are_kept_exactly():
    inp = {"file_path": "a.py", "old_string": "o" * 400, "new_string": "n" * 100}
    by_id, uses, _ = _trim_run([("Edit", inp, OKW)])
    assert uses["p0"]["input"] == inp and by_id["p0"].reason != TRIM_REASON


def test_recent_write_is_not_trimmed():
    msgs = _calls_history(("Write", {"file_path": "a.py", "content": BIG}, OKW))
    n = len(pair_calls(msgs))
    result = compact(msgs, Config(keep_recent=n, cwd=TRIM_CWD), fake_ask({}))
    by_id = {d.call_id: d for d in result.decisions}
    assert by_id["p0"].reason == "recent"
    use_block = next(b for m in result.messages if isinstance(m["content"], list) for b in m["content"]
                     if b.get("id") == "p0")
    assert use_block["input"]["content"] == BIG


def test_path_pinned_write_is_not_trimmed():
    cfg = Config(keep_recent=2, cwd=TRIM_CWD, pin_paths=("app/erd.md",))
    by_id, uses, _ = _trim_run([("Write", {"file_path": "app/erd.md", "content": BIG}, OKW)], config=cfg)
    assert by_id["p0"].reason.startswith("pinned path") and uses["p0"]["input"]["content"] == BIG


def test_write_with_an_error_result_is_not_trimmed():
    msgs = _calls_history(("Write", {"file_path": "a.py", "content": BIG}, "permission denied"))
    msgs[2]["content"][0]["is_error"] = True
    result = compact(msgs, Config(keep_recent=2, cwd=TRIM_CWD), fake_ask({"p0": (0.9, 0.9)}))
    use_block = next(b for m in result.messages if isinstance(m["content"], list) for b in m["content"]
                     if b.get("id") == "p0")
    assert use_block["input"]["content"] == BIG
    assert next(d for d in result.decisions if d.call_id == "p0").reason == "scored"


def test_dropped_write_is_still_dropped_and_other_tools_are_not_trimmed():
    by_id, uses, _ = _trim_run([("Write", {"file_path": "a.py", "content": BIG}, OKW),
                                ("Bash", {"command": "echo " + "y" * 900}, OKW)],
                               scores={"p0": (0.0, 0.0), "p1": (0.9, 0.9)})
    assert by_id["p0"].action == "drop" and "p0" not in uses
    assert by_id["p1"].reason == "scored" and uses["p1"]["input"]["command"] == "echo " + "y" * 900


def test_trim_input_tools_is_configurable_and_has_the_default_set():
    assert Config().trim_input_tools == ("Write", "Edit", "MultiEdit", "NotebookEdit")
    by_id, uses, _ = _trim_run([("Write", {"file_path": "a.py", "content": BIG}, OKW)],
                               config=Config(keep_recent=2, cwd=TRIM_CWD, trim_input_tools=()))
    assert uses["p0"]["input"]["content"] == BIG and by_id["p0"].reason == "scored"


def test_write_without_any_path_key_is_not_trimmed():
    _, uses, _ = _trim_run([("Write", {"content": BIG}, OKW)])
    assert uses["p0"]["input"]["content"] == BIG


def test_input_is_never_mutated_by_trimming():
    msgs = _calls_history(("Write", {"file_path": "a.py", "content": BIG}, OKW))
    before = copy.deepcopy(msgs)
    compact(msgs, Config(keep_recent=2, cwd=TRIM_CWD), fake_ask({"p0": (0.9, 0.9)}))
    assert msgs == before
