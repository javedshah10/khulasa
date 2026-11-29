"""Tests for generic pin profiles, unpin globs and the jev-pins file. No network."""
import json
import subprocess
from pathlib import Path

import pytest

from jev_compaction import hook
from jev_compaction.core import Call, Config, pin_reason

ROOT = Path(__file__).resolve().parent.parent
PINS = ROOT / "pins.json"
PROJECT_ROOT = "C:/projects/owned-example"
MIGRATION = "migrations/0042_roles.sql"


def profile_config(cwd=PROJECT_ROOT, pins_path=PINS):
    return hook.load_config(cwd, pins_path)


def call(**inp):
    return Call("c", "Read", inp, "ok", False, 0)


def messages(paths):
    """A user message, one Read per path, six filler Reads, and a final response."""
    out = [{"role": "user", "text": "start", "toolUses": [], "handle": "h0"}]
    calls = list(paths) + [f"src/filler{i}.py" for i in range(6)]
    for i, path in enumerate(calls):
        out.append({"role": "assistant", "text": "", "handle": f"ha{i}",
                    "toolUses": [{"tool_use_id": f"c{i}", "tool": "Read",
                                  "input": {"file_path": path}}]})
        out.append({"role": "user", "text": "", "toolUses": [], "handle": f"hu{i}",
                    "toolResults": [{"tool_use_id": f"c{i}", "text": "x" * 2000,
                                     "isError": False}]})
    out.append({"role": "assistant", "text": "done", "toolUses": [], "handle": "hz"})
    return out


def run_hook(msgs, tmp_path, cwd, pins_path=PINS):
    seen = []

    def ask(state, questions):
        seen.append({name.rsplit(":", 1)[0] for name in questions})
        return {"answers": {name: {"noul": 0.0} for name in questions}}

    log = tmp_path / "decisions.jsonl"
    payload = {"trigger": "manual", "messages": msgs}
    if cwd is not None:
        payload["cwd"] = cwd
    out = hook.run(json.dumps(payload), ask=ask, off_path=tmp_path / "nope", log_path=log,
                   pins_path=pins_path)
    entries = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    return out, seen, entries


def scored_ids(seen):
    return set().union(*seen) if seen else set()


def test_committed_pins_json_parses_and_matches_owned_example():
    config, meta, warnings = profile_config()
    assert warnings == [] and meta["profile"] == "owned-example"
    assert config.unpin_paths == ("docs/api/examples/*.md",)
    assert not any(ord(ch) < 32 for pattern in config.pin_patterns for ch in pattern)


def test_migration_is_pinned_and_never_sent_to_jev(tmp_path):
    out, seen, entries = run_hook(messages([MIGRATION]), tmp_path, PROJECT_ROOT)
    assert "messages" in out
    assert scored_ids(seen) and "c0" not in scored_ids(seen)
    decision = next(d for d in entries[-1]["decisions"] if d["call_id"] == "c0")
    assert decision["action"] == "keep" and decision["reason"].startswith("pinned path")
    assert entries[-1]["profile"] == "owned-example"


def test_same_read_outside_example_is_not_project_pinned(tmp_path):
    _, seen, entries = run_hook(messages([MIGRATION]), tmp_path, "C:/projects/another-app")
    assert "c0" in scored_ids(seen)
    assert entries[-1]["profile"] == "default"


def test_no_cwd_uses_default_config(tmp_path):
    _, seen, entries = run_hook(messages([MIGRATION]), tmp_path, None)
    assert "c0" in scored_ids(seen) and entries[-1]["profile"] is None


@pytest.mark.parametrize("cwd", [
    f"{PROJECT_ROOT}-worktree", f"{PROJECT_ROOT}/.git/worktrees/example", f"{PROJECT_ROOT}/",
    PROJECT_ROOT.replace("/", "\\").lower(), f"{PROJECT_ROOT}/subfolder",
])
def test_example_root_variants_match(cwd):
    assert profile_config(cwd)[1]["profile"] == "owned-example"


@pytest.mark.parametrize("cwd", ["C:/projects/another-app", "C:/projects/examples/owned-project"])
def test_other_roots_use_default_profile(cwd):
    assert profile_config(cwd)[1]["profile"] == "default"


def test_empty_cwd_matches_no_profile():
    assert profile_config("")[1]["profile"] is None


@pytest.mark.parametrize("path", [
    "migrations/0042_roles.sql", "docs/api/reference.md", "docs/api/sub/reference.md",
])
def test_configured_example_globs_pin_paths(path):
    assert pin_reason(call(file_path=path), profile_config()[0]).startswith("pinned path")


def test_unpin_glob_disables_only_the_example_docs_path():
    config = profile_config()[0]
    assert pin_reason(call(file_path="docs/api/examples/snippet.md"), config) is None
    assert pin_reason(call(file_path="migrations/0042_roles.sql"), config)


@pytest.mark.parametrize("path", ["CLAUDE.md", "HANDOVER.md", "MEMORY.md", "memory/INDEX.md"])
@pytest.mark.parametrize("cwd", [PROJECT_ROOT, "C:/projects/another-app"])
def test_instruction_files_are_pinned_in_every_profile(cwd, path):
    assert pin_reason(call(file_path=path), profile_config(cwd)[0]).startswith("pinned path")


def test_unpin_does_not_touch_value_patterns():
    config = Config(pin_paths=("*invoice*",), unpin_paths=("docs/api/examples/*.md",),
                    pin_patterns=(r"\bHOLD\b",))
    result = Call("c", "Read", {"file_path": "docs/api/examples/invoice.md"}, "HOLD this", False, 0)
    assert pin_reason(result, config) == r"pinned value: \bHOLD\b"


@pytest.mark.parametrize("text", [
    "TEAMMATE DONE: shipped", "please HOLD", "TASK-42 is open", "MERGE now",
    "Evidence Checked: CI log", "message_post sent", "merge_script: refused",
    "lookup.cli query find", "handoff_tool.py send",
])
def test_generic_value_patterns_pin_results(text):
    c = Call("c", "Bash", {"command": "echo"}, text, False, 0)
    assert pin_reason(c, profile_config()[0]), text


@pytest.mark.parametrize("command", [
    "python message_post.py --text hello", "python tools/message_listen.py --since 10m",
    "merge_script.sh 56", "python -m lookup.cli --root ./data query find",
    "python handoff_tool.py send",
])
def test_generic_command_patterns_pin_calls(command):
    c = Call("c", "Bash", {"command": command}, "ok", False, 0)
    assert pin_reason(c, profile_config()[0]), command


@pytest.mark.parametrize("command", [
    "message_status --all", "merge later", "lookup_cli --help", "python -m pytest -q",
])
def test_generic_patterns_do_not_overpin(command):
    c = Call("c", "Bash", {"command": command}, "ok", False, 0)
    assert pin_reason(c, profile_config()[0]) is None, command


def git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def slash(path):
    return str(path).replace("\\", "/")


def make_pins(tmp_path, root, pins_file=True):
    path = tmp_path / "pins.json"
    path.write_text(json.dumps({"profiles": [{"name": "t", "roots": [root], "pin_paths": ["a.txt"],
                                              "pins_file": pins_file}]}), encoding="utf-8")
    return path


def init_repo(tmp_path, pins_text=None):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    if pins_text is not None:
        (repo / ".git" / "info").mkdir(exist_ok=True)
        (repo / ".git" / "info" / "jev-pins").write_text(pins_text, encoding="utf-8")
    return repo


def test_jev_pins_file_adds_globs(tmp_path):
    repo = init_repo(tmp_path, "# comment\n\nsecret/*.key\n  extra.cfg  \n")
    config, meta, warnings = hook.load_config(str(repo), make_pins(tmp_path, slash(repo)))
    assert warnings == []
    assert config.pin_paths == ("a.txt", "secret/*.key", "extra.cfg")
    assert meta == {"profile": "t", "pins_file_globs": 2}


def test_jev_pins_file_read_from_worktree_common_dir(tmp_path):
    repo = init_repo(tmp_path, "wt.glob\n")
    git(repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "--allow-empty", "-qm", "x")
    tree = tmp_path / "wt"
    git(repo, "worktree", "add", "-q", str(tree))
    config, meta, _ = hook.load_config(str(tree), make_pins(tmp_path, slash(tree)))
    assert "wt.glob" in config.pin_paths and meta["pins_file_globs"] == 1


def test_pins_file_off_when_flag_false(tmp_path):
    repo = init_repo(tmp_path, "x\n")
    config, _, _ = hook.load_config(str(repo), make_pins(tmp_path, slash(repo), False))
    assert config.pin_paths == ("a.txt",)


def test_missing_git_does_not_crash(tmp_path, monkeypatch):
    def boom(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(hook.subprocess, "run", boom)
    config, meta, warnings = hook.load_config(str(tmp_path), make_pins(tmp_path, slash(tmp_path)))
    assert config.pin_paths == ("a.txt",) and meta["pins_file_globs"] == 0 and warnings == []


def test_not_a_repo_gives_no_extra_pins(tmp_path):
    plain = tmp_path / "plain"
    plain.mkdir()
    config, meta, _ = hook.load_config(str(plain), make_pins(tmp_path, slash(plain)))
    assert meta == {"profile": "t", "pins_file_globs": 0} and config.pin_paths == ("a.txt",)


@pytest.mark.parametrize("content", [
    "{not json", '{"profiles": 5}', '{"nope": []}', '{"profiles": [{"roots": "x"}]}',
    '{"profiles": [{"roots": ["*"], "pin_patterns": ["("]}]}',
])
def test_bad_pins_json_uses_default_config_not_fallback(tmp_path, content):
    bad = tmp_path / "bad.json"
    bad.write_text(content, encoding="utf-8")
    out, seen, entries = run_hook(messages([MIGRATION]), tmp_path, PROJECT_ROOT, pins_path=bad)
    assert "messages" in out and "fallback" not in out
    assert "c0" in scored_ids(seen)
    assert entries[0]["status"] == "warning" and "pins.json ignored" in entries[0]["reason"]
    assert entries[-1]["status"] == "compacted" and entries[-1]["profile"] is None


def test_missing_pins_json_is_silent_default(tmp_path):
    out, seen, entries = run_hook(messages([MIGRATION]), tmp_path, PROJECT_ROOT,
                                  pins_path=tmp_path / "none.json")
    assert "messages" in out and "c0" in scored_ids(seen)
    assert [entry["status"] for entry in entries] == ["compacted"]
