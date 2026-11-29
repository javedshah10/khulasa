"""Grok's review fixes: safe trimming of written content, windows on long lines, recovery pointers."""
import json

import pytest

from jev_compaction.core import Config, compact
from test_core import BIG, OKW, TRIM_CWD, TRIM_REASON, _calls_history, _run, _trim_run, fake_ask


def _trim_items(*items, cwd=TRIM_CWD):
    return _trim_run(list(items), config=Config(keep_recent=2, cwd=cwd))


def _write(path="app/a.py", content=BIG, res=OKW, tool="Write"):
    return (tool, {"file_path": path, "content": content}, res)


def _trimmed(by_id, cid="p0"):
    return by_id[cid].reason == TRIM_REASON


def _with_later(*later):
    """A trimmed-candidate Write, then the later calls; every call is scored 'keep'."""
    scores = {f"p{i}": (0.9, 0.9) for i in range(len(later) + 1)}
    return _trim_run([_write()] + list(later), scores=scores, config=Config(keep_recent=2, cwd=TRIM_CWD))


# --- 1. trimming only when the file is safely on disk -----------------------------------------------

def test_happy_path_success_texts_are_trimmed():
    for res in ("File created successfully at: app/a.py", "The file app/a.py has been updated.",
                "Updated successfully"):
        by_id, _, _ = _trim_items(_write(res=res))
        assert _trimmed(by_id), res
    by_id, uses, _ = _trim_items(("NotebookEdit", {"notebook_path": "nb.ipynb", "new_source": BIG,
                                                  "cell_id": "c1"}, "Updated cell c1 with new source"))
    assert _trimmed(by_id) and uses["p0"]["input"]["notebook_path"] == "nb.ipynb"


@pytest.mark.parametrize("res", ["EACCES: permission denied, open 'app/a.py'",
                                 "ENOSPC: no space left on device", "ok", ""])
def test_a_failure_text_is_not_trimmed_even_when_is_error_is_false(res):
    by_id, uses, _ = _trim_items(_write(res=res))
    assert not _trimmed(by_id) and uses["p0"]["input"]["content"] == BIG


def test_a_later_write_to_the_same_path_blocks_the_trim():
    by_id, uses, _ = _with_later(_write("app/a.py", content=BIG + "more"))
    assert not _trimmed(by_id) and uses["p0"]["input"]["content"] == BIG
    by_id, _, _ = _with_later(_write("app/b.py"))
    assert _trimmed(by_id)                                  # a different path does not block


@pytest.mark.parametrize("tool,command", [
    ("Bash", "rm app/a.py"), ("Bash", "rm -f a.py"), ("Bash", "mv app/a.py /tmp/old.py"),
    ("Bash", "git checkout -- app/a.py"), ("Bash", "git restore a.py"),
    ("Bash", "git reset --hard"), ("Bash", "git stash"), ("PowerShell", "Remove-Item app\\a.py"),
    ("Bash", "del app\\a.py"), ("Bash", "git reset HEAD~1 -- a.py"),
])
def test_a_later_delete_move_or_restore_blocks_the_trim(tool, command):
    by_id, uses, _ = _with_later((tool, {"command": command}, "done"))
    assert not _trimmed(by_id) and uses["p0"]["input"]["content"] == BIG, command


@pytest.mark.parametrize("command", ["cat app/a.py", "echo rm", "pytest tests/", "rm other.txt",
                                     "git checkout main", "git status a.py"])
def test_later_harmless_commands_do_not_block(command):
    by_id, _, _ = _with_later(("Bash", {"command": command}, "done"))
    assert _trimmed(by_id), command


def test_a_later_edit_does_not_block():
    by_id, _, _ = _with_later(("Edit", {"file_path": "app/a.py", "old_string": "a", "new_string": "b"}, OKW))
    assert _trimmed(by_id)                                  # the file on disk is the truth


@pytest.mark.parametrize("path", ["C:/projects/other/x.py", "/home/test/AppData/Local/Temp/claude/x.py",
                                  "../x.py", "/etc/x.py", "C:/projects/proj-two/x.py", "C:\\projects\\other\\x.py"])
def test_paths_outside_the_cwd_are_never_trimmed(path):
    by_id, uses, _ = _trim_items(_write(path))
    assert not _trimmed(by_id) and uses["p0"]["input"]["content"] == BIG, path


@pytest.mark.parametrize("cwd,path", [("C:/projects/proj", "C:/projects/proj/app/a.py"), ("C:\\projects\\proj", "C:\\projects\\proj\\app\\a.py"),
                                      ("C:/projects/Proj/", "C:/projects/proj/app/a.py"), ("C:/projects/proj", "app/a.py"),
                                      ("C:/projects/proj", "./app/a.py")])
def test_paths_inside_the_cwd_are_trimmed(cwd, path):
    by_id, _, _ = _trim_items(_write(path), cwd=cwd)
    assert _trimmed(by_id), (cwd, path)


def test_no_known_cwd_means_no_trimming():
    by_id, uses, _ = _trim_run([_write()], config=Config(keep_recent=2))
    assert not _trimmed(by_id) and uses["p0"]["input"]["content"] == BIG


def test_no_path_key_at_all_is_not_trimmed():
    by_id, uses, _ = _trim_items(("Write", {"content": BIG}, OKW))
    assert not _trimmed(by_id) and uses["p0"]["input"]["content"] == BIG


# --- 2. lines kept: windows around matches on long lines --------------------------------------------

def _lines_kept(text, cfg=None, tool="Bash", inp=None):
    _, content, _, _ = _run(_calls_history((tool, inp or {"command": "run"}, text)), cfg or Config(keep_recent=2))
    return content["p0"]


def test_a_match_at_the_end_of_a_very_long_line_is_kept_with_a_window():
    text = "y" * 450 + "\n" + "x" * 5000 + " 61 passed"
    out = _lines_kept(text)
    assert "61 passed" in out
    assert "\u2026" + "x" * 199 + " 61 passed" in out
    assert "x" * 300 not in out and len(out) < 1200


def test_window_marks_cut_sides_and_leaves_short_lines_alone():
    text = "h" * 450 + "\n" + "a" * 900 + " PR #12 abcdef0 " + "b" * 900 + "\nshort 61 passed line\n" + "t" * 100
    out = _lines_kept(text)
    assert "\u2026" + "a" * 199 + " PR #12 abcdef0 " + "b" * 199 + "\u2026" in out
    assert "\nshort 61 passed line\n" in out and "\u2026short" not in out


def test_a_match_inside_the_head_is_skipped_and_a_straddling_line_does_not_eat_the_cap():
    text = "z" * 380 + " 61 passed " + "q" * 3000 + "\nPR #12 abcdef0 merged"
    out = _lines_kept(text, Config(keep_recent=2, pinned_lines_max_chars=100))
    assert "PR #12 abcdef0 merged" in out
    assert out.count("61 passed") == 1
    assert "kept head and 1 matching lines" in out


# --- 3. recovery pointers ---------------------------------------------------------------------------

PVT = (r"PVTI_\w+",)


def _grep_dump():
    return "\n".join(f"src/app.py:{i}: PVTI_abcdef{i:04d} ok" for i in range(300))


def _pvt_cfg():
    return Config(keep_recent=2, pin_patterns=PVT)


def test_grep_hint_names_the_pattern_and_path_not_a_reread():
    out = _lines_kept(_grep_dump(), _pvt_cfg(), "Grep", {"path": "src/app.py", "pattern": "PVTI"})
    assert out.endswith("re-run Grep `PVTI` in src/app.py for the full text]")
    assert "re-read" not in out


def test_glob_hint_and_the_path_keys():
    out = _lines_kept(_grep_dump(), _pvt_cfg(), "Glob", {"pattern": "**/*.py", "path": "src"})
    assert out.endswith("re-run Glob `**/*.py` in src for the full text]")
    out = _lines_kept(_grep_dump(), _pvt_cfg(), "LS", {"path": "src"})
    assert out.endswith("re-read src for the full text]")
    out = _lines_kept(_grep_dump(), _pvt_cfg(), "Bash", {"notebook_path": "n.ipynb"})
    assert out.endswith("re-read n.ipynb for the full text]")


def test_a_scored_truncate_with_no_recovery_pointer_keeps_the_whole_result():
    msgs = _calls_history(("Task", {"prompt": "do it"}, "x" * 2000))
    result = compact(msgs, Config(keep_recent=2), fake_ask({"p0": (0.9, 0.1)}))
    d = result.decisions[0]
    assert (d.action, d.reason) == ("keep", "no recovery pointer") and (d.call_p, d.result_p) == (0.9, 0.1)
    assert "x" * 2000 in json.dumps(result.messages)
    noise = compact(msgs, Config(keep_recent=2), fake_ask({"p0": (0.30, 0.1)}))   # the noise margin too
    assert noise.decisions[0].action == "keep"
    dropped = compact(msgs, Config(keep_recent=2), fake_ask({"p0": (0.0, 0.0)}))  # drops are unchanged
    assert dropped.decisions[0].action == "drop"
