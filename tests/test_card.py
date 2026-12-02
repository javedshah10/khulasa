"""Offline contract tests for the deterministic resume card."""
from __future__ import annotations

import builtins
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import jev_compaction.card as card_module
from jev_compaction.card import build_card


REPO_ROOT = Path(__file__).resolve().parents[1]


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True,
                          text=True, encoding="utf-8").stdout.strip()


def _repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-b", "main")
    _git(root, "config", "user.email", "test@example.invalid")
    _git(root, "config", "user.name", "Card Test")
    (root / "tracked.txt").write_text("one\n", encoding="utf-8")
    _git(root, "add", "tracked.txt")
    _git(root, "commit", "-m", "first commit")
    (root / "tracked.txt").write_text("two\n", encoding="utf-8")
    _git(root, "commit", "-am", "second commit")
    (root / "tracked.txt").write_text("working tree change\n", encoding="utf-8")
    (root / "untracked.txt").write_text("new file\n", encoding="utf-8")
    return root


def _project(tmp_path: Path, cwd: Path, sections: list[str], *, name: str = "test",
             owner: str | None = None, per_session: bool = False,
             session_files: dict | None = None, session_headings: dict | None = None) -> Path:
    project_dir = tmp_path / "card-project"
    project_dir.mkdir(exist_ok=True)
    options: dict = {}
    if owner is not None:
        options["owner"] = owner
    if per_session:
        options["per_session"] = True
    if session_files:
        options["session_files"] = session_files
    if session_headings:
        options["session_headings"] = session_headings
    (project_dir / "cards.json").write_text(json.dumps({
        "profiles": [{"name": name, "roots": [str(cwd)], "sections": sections, "options": options}]
    }), encoding="utf-8")
    return project_dir


def _erp_sections() -> list[str]:
    return [
        "user", "alerts", "live", "checkpoint", "story", "git", "erp_facts", "project_log", "pointers", "stats",
    ]


def _handover(root: Path, block: str) -> None:
    (root / "HANDOVER.md").write_text(
        "# Handover\n<!-- RESUME-CARD -->" + block + "<!-- /RESUME-CARD -->\n## Other\nignore\n",
        encoding="utf-8",
    )


def _stub_commands(monkeypatch, *, watcher_lines: str = "", open_prs: list | None = None,
                   own_pr: dict | None = None, watcher_timeout: bool = False,
                   gh_failure: bool = False) -> None:
    real_run = subprocess.run

    def fake_run(args, *positional, **kwargs):
        if args and args[0] == "git":
            return real_run(args, *positional, **kwargs)
        if args and args[0] == "powershell":
            if watcher_timeout:
                raise subprocess.TimeoutExpired(args, timeout=kwargs.get("timeout", 5))
            return subprocess.CompletedProcess(args, 0, watcher_lines, "")
        if args and args[0] == "gh":
            if gh_failure:
                raise subprocess.CalledProcessError(1, args)
            if "list" in args:
                return subprocess.CompletedProcess(args, 0, json.dumps(open_prs or []), "")
            if own_pr is not None:
                return subprocess.CompletedProcess(args, 0, json.dumps(own_pr), "")
            raise subprocess.CalledProcessError(1, args)
        return real_run(args, *positional, **kwargs)

    monkeypatch.setattr(card_module.subprocess, "run", fake_run)


def _fresh_written() -> datetime:
    return datetime.now(timezone.utc) - timedelta(hours=2)


def _set_mtime(path: Path, when: datetime) -> None:
    timestamp = when.timestamp()
    os.utime(path, (timestamp, timestamp))


def test_shipped_profile_selection_is_normalized_and_scoped():
    profiles = card_module._load_profiles(str(REPO_ROOT))
    select = lambda path: card_module._select_profile(path, profiles)["name"]

    main = r"C:/projects/owned-example"
    assert select(main) == "owned-example"
    assert select(main + r"\backend") == "owned-example"
    assert select(r"C:/projects/session-example") == "session-example"
    assert select(r"C:/projects/other/project") == "default"


def test_checkpoint_block_is_lifted_exactly_and_old_timestamp_is_marked(tmp_path):
    root = _repo(tmp_path)
    project = _project(tmp_path, root, ["checkpoint"])
    block = "\nWritten: 2020-01-01T00:00:00Z\nline one\n  exact spacing  \n"
    _handover(root, block)

    result = build_card(str(root), None, str(project))

    assert "## Checkpoint\n" + block in result
    assert "STALE (" in result and "h old)" in result
    assert "exact spacing  " in result
    assert "Other" not in result


def test_missing_checkpoint_block_has_required_message(tmp_path):
    root = _repo(tmp_path)
    project = _project(tmp_path, root, ["checkpoint"])
    (root / "HANDOVER.md").write_text("# Handover\nno marked section\n", encoding="utf-8")

    result = build_card(str(root), None, str(project))

    assert "no checkpoint block in HANDOVER.md" in result


def test_user_section_is_newest_first_verbatim_and_skips_wrappers(tmp_path):
    root = _repo(tmp_path)
    project = _project(tmp_path, root, ["user"])
    messages = [
        {"role": "user", "text": "old"},
        {"role": "user", "text": "<system wrapper>"},
        {"role": "assistant", "text": "ignore"},
        {"role": "user", "text": "line one\nline two"},
        {"role": "user", "text": "recent"},
        {"role": "user", "text": "z" * 350},
    ]

    result = build_card(str(root), messages, str(project))

    assert "## The user's last words (newest first)\n" + "z" * 300 in result
    assert result.index("z" * 20) < result.index("recent") < result.index("line one\nline two")
    assert "old" not in result and "<system wrapper>" not in result and "ignore" not in result
    assert "z" * 301 not in result


def test_user_section_skips_blank_and_compaction_wrapper_text(tmp_path):
    root = _repo(tmp_path)
    project = _project(tmp_path, root, ["user"])
    messages = [
        {"role": "user", "text": "  \n  "},
        {"role": "user", "text": "This session is being continued after compaction."},
        {"role": "user", "text": "[Compaction just happened; resume here"},
        {"role": "user", "text": "The jev-compaction plugin sent a message"},
        {"role": "user", "text": "Another Claude session sent a message"},
        {"role": "user", "text": "Compaction finished. Follow the reminder."},
        {"role": "user", "text": "  Keep the parser behavior stable.  "},
    ]

    result = build_card(str(root), messages, str(project))

    assert "## The user's last words (newest first)\nKeep the parser behavior stable." in result
    assert "This session is being continued" not in result
    assert "Compaction just happened" not in result
    assert "plugin sent a message" not in result
    assert "Another Claude session" not in result
    assert "Compaction finished." not in result


def test_user_section_is_omitted_when_only_blank_and_wrapper_text_remain(tmp_path):
    root = _repo(tmp_path)
    project = _project(tmp_path, root, ["user"])
    messages = [
        {"role": "user", "text": " \t\n "},
        {"role": "user", "text": "Compaction finished. Follow the reminder."},
    ]

    result = build_card(str(root), messages, str(project))

    assert "the user's last words" not in result


def test_git_reports_tracked_changes_separately_from_untracked(tmp_path):
    root = _repo(tmp_path)
    project = _project(tmp_path, root, ["git"])

    result = build_card(str(root), None, str(project))

    assert "branch: main" in result
    assert "HEAD " + _git(root, "rev-parse", "--short", "HEAD") + " second commit" in result
    assert "dirty: 1\n  tracked.txt" in result
    assert "untracked: 1" in result
    assert "untracked.txt" not in result
    assert "second commit" in result and "first commit" in result


def test_alerts_false_when_messages_handled_teammate_old_and_watchers_present(tmp_path, monkeypatch):
    root = _repo(tmp_path)
    project = _project(tmp_path, root, ["alerts"])
    inbox = tmp_path / "messages" / "inbox"
    inbox.mkdir(parents=True)
    (inbox / "handled.md").write_text("private inbox body", encoding="utf-8")
    monkeypatch.setattr(card_module, "DISCORD_INBOX", inbox)
    written = _fresh_written()
    _handover(root, f"\nWritten: {written.isoformat()}\nLAST-MESSAGE-HANDLED: handled.md\n")
    teammate_dir = root / "docs" / "mailbox" / "from-teammate"
    teammate_dir.mkdir(parents=True)
    teammate_file = teammate_dir / "older.md"
    teammate_file.write_text("private teammate body", encoding="utf-8")
    _set_mtime(teammate_file, written - timedelta(minutes=1))
    _stub_commands(monkeypatch, watcher_lines="message_listen.py\nteammate_watch.sh\nreview_watch.sh")

    result = build_card(str(root), None, str(project))

    assert "## Alerts" not in result
    assert "private inbox body" not in result and "private teammate body" not in result


def test_alerts_report_unhandled_files_and_missing_watcher_names_only(tmp_path, monkeypatch):
    root = _repo(tmp_path)
    project = _project(tmp_path, root, ["alerts"])
    inbox = tmp_path / "messages" / "inbox"
    inbox.mkdir(parents=True)
    (inbox / "new-message.md").write_text("DO NOT INCLUDE THIS BODY", encoding="utf-8")
    monkeypatch.setattr(card_module, "DISCORD_INBOX", inbox)
    written = _fresh_written()
    _handover(root, f"\nWritten: {written.isoformat()}\nLAST-MESSAGE-HANDLED: older.md\n")
    teammate_dir = root / "docs" / "mailbox" / "from-teammate"
    teammate_dir.mkdir(parents=True)
    teammate_file = teammate_dir / "teammate-update.md"
    teammate_file.write_text("DO NOT INCLUDE THIS teammate BODY", encoding="utf-8")
    _set_mtime(teammate_file, written + timedelta(minutes=1))
    _stub_commands(monkeypatch, watcher_lines="message_listen.py\nteammate_watch.sh")

    result = build_card(str(root), None, str(project))

    assert "UNANSWERED Messages: new-message.md" in result
    assert "teammate file newer than checkpoint: teammate-update.md" in result
    assert "watcher missing: reviewer" in result
    assert "DO NOT INCLUDE THIS BODY" not in result and "DO NOT INCLUDE THIS teammate BODY" not in result


def test_alert_timeout_is_visible(tmp_path, monkeypatch):
    root = _repo(tmp_path)
    project = _project(tmp_path, root, ["alerts"])
    inbox = tmp_path / "messages"
    inbox.mkdir()
    monkeypatch.setattr(card_module, "DISCORD_INBOX", inbox)
    _stub_commands(monkeypatch, watcher_timeout=True)

    result = build_card(str(root), None, str(project))

    assert "## Alerts" in result
    assert "unknown (timeout)" in result


def test_live_running_tasks_follow_completion_and_show_latest_description(tmp_path):
    root = _repo(tmp_path)
    project = _project(tmp_path, root, ["live"])
    messages = [
        {"role": "assistant", "toolUses": [{
            "tool_use_id": "task-1", "tool": "Task",
            "input": {"description": "finish the first review"},
        }]},
        {"role": "user", "toolResults": [{
            "tool_use_id": "task-1", "text": "running in background with ID: first123",
        }]},
        {"role": "user", "text": "<task-notification><task-id>first123</task-id><status>completed</status></task-notification>"},
        {"role": "assistant", "toolUses": [{
            "tool_use_id": "task-2", "tool": "Task",
            "input": {"description": "check the card contract"},
        }]},
        {"role": "user", "toolResults": [{
            "tool_use_id": "task-2", "text": "Monitor started (task second456)",
        }]},
    ]

    result = build_card(str(root), messages, str(project))

    assert "Running: second456 check the card contract" in result
    assert "first123" not in result


def test_live_running_task_ends_when_its_output_file_shows_exit(tmp_path):
    # Completion notices can be outside the messages; the output file signals exit.
    root = _repo(tmp_path)
    project = _project(tmp_path, root, ["live"])
    done_file = tmp_path / "done.output"
    done_file.write_text("teammate replied: ruling.md\n\n[exited with code 0]\n", encoding="utf-8")
    live_file = tmp_path / "live.output"
    live_file.write_text("watching...\n", encoding="utf-8")
    messages = [
        {"role": "assistant", "toolUses": [
            {"tool_use_id": "a", "tool": "Bash", "input": {"description": "teammate watcher"}},
        {"tool_use_id": "b", "tool": "Bash", "input": {"description": "message watcher"}},
        ]},
        {"role": "user", "toolResults": [
            {"tool_use_id": "a", "text": f"Command running in background with ID: bdone1. Output is being written to: {done_file}"},
            {"tool_use_id": "b", "text": f"Command running in background with ID: blive2. Output is being written to: {live_file}"},
        ]},
    ]

    result = build_card(str(root), messages, str(project))

    assert "blive2 message watcher" in result
    assert "bdone1" not in result


def test_live_taskstop_ends_named_task(tmp_path):
    root = _repo(tmp_path)
    project = _project(tmp_path, root, ["live"])
    messages = [
        {"role": "assistant", "toolUses": [{
            "tool_use_id": "task-1", "tool": "Task",
            "input": {"description": "long running task"},
        }]},
        {"role": "user", "toolResults": [{
            "tool_use_id": "task-1", "text": "running in background with ID: stop123",
        }]},
        {"role": "assistant", "toolUses": [{
            "tool_use_id": "stop-call", "tool": "TaskStop", "input": {"task_id": "stop123"},
        }]},
    ]

    result = build_card(str(root), messages, str(project))

    assert "Running: none seen" in result
    assert "stop123" not in result


def test_live_messages_reply_after_read_suppresses_unanswered_alert(tmp_path, monkeypatch):
    root = _repo(tmp_path)
    project = _project(tmp_path, root, ["alerts", "live"])
    inbox = tmp_path / "messages" / "inbox"
    inbox.mkdir(parents=True)
    filename = "2026-09-30-98421.md"
    (inbox / filename).write_text(
        "---\nsent: 2026-09-30T09:41:00+03:00\n---\nprivate message body\n", encoding="utf-8",
    )
    monkeypatch.setattr(card_module, "DISCORD_INBOX", inbox)
    _handover(root, f"\nWritten: {_fresh_written().isoformat()}\nLAST-MESSAGE-HANDLED: older.md\n")
    _stub_commands(monkeypatch, watcher_lines="message_listen.py\nteammate_watch.sh\nreview_watch.sh")
    messages = [
        {"role": "assistant", "toolUses": [{
            "tool_use_id": "read", "tool": "Bash", "input": {"command": f"cat {filename}"},
        }]},
        {"role": "assistant", "toolUses": [{
            "tool_use_id": "post", "tool": "Bash",
            "input": {"command": "python message_post.py --channel queries --message reply"},
        }]},
    ]

    result = build_card(str(root), messages, str(project))

    assert "(sent 2026-09-30T09:41:00+03:00)" in result
    assert "replied after reading: yes (queries)" in result
    assert "UNANSWERED Messages" not in result
    assert "private message body" not in result


def test_live_messages_read_without_later_post_keeps_unanswered_alert(tmp_path, monkeypatch):
    root = _repo(tmp_path)
    project = _project(tmp_path, root, ["alerts", "live"])
    inbox = tmp_path / "messages" / "inbox"
    inbox.mkdir(parents=True)
    filename = "incoming-12345.md"
    (inbox / filename).write_text("---\nsent: today\n---\nbody", encoding="utf-8")
    monkeypatch.setattr(card_module, "DISCORD_INBOX", inbox)
    _handover(root, f"\nWritten: {_fresh_written().isoformat()}\nLAST-MESSAGE-HANDLED: older.md\n")
    _stub_commands(monkeypatch, watcher_lines="message_listen.py\nteammate_watch.sh\nreview_watch.sh")
    messages = [{"role": "assistant", "toolUses": [{
        "tool_use_id": "read", "tool": "Bash", "input": {"command": f"cat {filename}"},
    }]}]

    result = build_card(str(root), messages, str(project))

    assert "replied after reading: NO" in result
    assert "UNANSWERED Messages: " + filename in result


def test_live_messages_post_before_read_does_not_count(tmp_path, monkeypatch):
    root = _repo(tmp_path)
    project = _project(tmp_path, root, ["alerts", "live"])
    inbox = tmp_path / "messages" / "inbox"
    inbox.mkdir(parents=True)
    filename = "incoming-12345.md"
    (inbox / filename).write_text("---\nsent: today\n---\nbody", encoding="utf-8")
    monkeypatch.setattr(card_module, "DISCORD_INBOX", inbox)
    _handover(root, f"\nWritten: {_fresh_written().isoformat()}\nLAST-MESSAGE-HANDLED: older.md\n")
    _stub_commands(monkeypatch, watcher_lines="message_listen.py\nteammate_watch.sh\nreview_watch.sh")
    messages = [
        {"role": "assistant", "toolUses": [{
            "tool_use_id": "post", "tool": "Bash",
            "input": {"command": "python message_post.py --channel queries --message reply"},
        }]},
        {"role": "assistant", "toolUses": [{
            "tool_use_id": "read", "tool": "Bash", "input": {"command": f"cat {filename}"},
        }]},
    ]

    result = build_card(str(root), messages, str(project))

    assert "replied after reading: NO" in result
    assert "UNANSWERED Messages: " + filename in result


def test_live_working_directories_are_distinct_and_newest_first(tmp_path):
    root = _repo(tmp_path)
    project = _project(tmp_path, root, ["live"])
    messages = [
        {"role": "assistant", "toolUses": [{"tool": "Bash", "input": {"command": 'cd "/workspace/one" && git status'}}]},
        {"role": "assistant", "toolUses": [{"tool": "Bash", "input": {"command": "cd /workspace/two && git status"}}]},
        {"role": "assistant", "toolUses": [{"tool": "Bash", "input": {"command": 'cd "/workspace/one" && git status'}}]},
        {"role": "assistant", "toolUses": [{"tool": "Bash", "input": {"command": "cd /workspace/three && git status"}}]},
        {"role": "assistant", "toolUses": [{"tool": "PowerShell", "input": {"command": 'Set-Location -Path "C:/projects/four"'}}]},
    ]

    result = build_card(str(root), messages, str(project))

    assert "Working in: C:/projects/four; /workspace/three; /workspace/one" in result
    assert "/workspace/two" not in result


def test_live_section_stays_bounded_and_card_keeps_hard_cap(tmp_path):
    root = _repo(tmp_path)
    project = _project(tmp_path, root, ["live", "user", "checkpoint"])
    messages = []
    for index in range(5):
        use_id = f"task-{index}"
        messages.extend([
            {"role": "assistant", "toolUses": [{
                "tool_use_id": use_id, "tool": "Task", "input": {"description": "d" * 2_000},
            }]},
            {"role": "user", "toolResults": [{
                "tool_use_id": use_id, "text": f"running in background with ID: task{index}"
            }]},
        ])
    messages.extend({"role": "assistant", "toolUses": [{
        "tool": "Bash", "input": {"command": f'cd "C:/projects/workspace/{index}-' + "x" * 100 + '"'},
    }]} for index in range(3))
    messages.append({"role": "user", "text": "last words " + "x" * 300})
    _handover(root, "c" * 1_600)
    context = card_module._live_context(messages, {"messages": ("ok", None)})

    live_section = card_module._live_section(context)
    result = build_card(str(root), messages, str(project))

    assert len(live_section) <= 700
    assert len(result) <= 2_500
    assert "## Live (from this session's transcript)" in result


def test_live_is_omitted_when_messages_are_missing_or_empty(tmp_path):
    root = _repo(tmp_path)
    project = _project(tmp_path, root, ["live"])

    assert "## Live" not in build_card(str(root), None, str(project))
    assert "## Live" not in build_card(str(root), [], str(project))


def test_erp_facts_show_open_pr_summary_and_latest_filename_only(tmp_path, monkeypatch):
    root = _repo(tmp_path)
    project = _project(tmp_path, root, ["erp_facts"])
    teammate_dir = root / "docs" / "mailbox" / "from-teammate"
    teammate_dir.mkdir(parents=True)
    (teammate_dir / "LATEST-BRIEF.md").write_text("PRIVATE MESSAGE BODY", encoding="utf-8")
    long_title = "T" * 80
    _stub_commands(monkeypatch, open_prs=[{
        "number": 123, "headRefOid": "1234567890abcdef", "title": long_title,
    }])

    result = build_card(str(root), None, str(project))

    assert "#123 1234567 " + long_title[:60] in result
    assert "LATEST-BRIEF.md" in result
    assert "PRIVATE MESSAGE BODY" not in result
    assert long_title[:61] not in result


def test_team_sections_include_brief_own_pr_and_team_line(tmp_path, monkeypatch):
    root = _repo(tmp_path)
    project = _project(tmp_path, root, ["brief", "own_pr", "git_ahead", "git", "team_line", "pointers"])
    older = tmp_path / "old-BRIEF.md"
    newer = tmp_path / "new-BRIEF-v2.md"
    older.write_text("old", encoding="utf-8")
    newer.write_text("new", encoding="utf-8")
    _set_mtime(older, datetime.now(timezone.utc) - timedelta(days=1))
    _set_mtime(newer, datetime.now(timezone.utc))
    _stub_commands(monkeypatch, own_pr={"number": 42, "headRefOid": "abcdef123456"})

    result = build_card(str(root), None, str(project))

    assert str(newer) in result and str(older) not in result
    assert "## Own PR\nPR #42 abcdef1" in result
    assert "## Git ahead\nnone" in result
    assert result.index("## Brief") < result.index("## Own PR") < result.index("## Git ahead")
    assert "Do not start watchers or edit HANDOVER: those are the lead agent's." in result
    assert "This card is pointers, not proof: verify before acting." in result


def test_pointers_include_newest_session_transcript_from_profile_home(tmp_path, monkeypatch):
    root = _repo(tmp_path)
    project = _project(tmp_path, root, ["pointers"])
    home = tmp_path / "profile-home"
    mangled = "".join(char if char.isalnum() or char == "-" else "-" for char in str(root))
    transcript_dir = home / ".claude" / "projects" / mangled
    transcript_dir.mkdir(parents=True)
    older = transcript_dir / "older.jsonl"
    newer = transcript_dir / "newer.jsonl"
    older.write_text("old", encoding="utf-8")
    newer.write_text("new", encoding="utf-8")
    _set_mtime(older, datetime.now(timezone.utc) - timedelta(minutes=2))
    _set_mtime(newer, datetime.now(timezone.utc))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))

    result = build_card(str(root), None, str(project))

    assert f"Full history: ~/.claude/projects/{mangled}/newer.jsonl" in result
    assert "older.jsonl" not in result


def test_pointers_omit_full_history_when_project_transcript_folder_is_missing(
        tmp_path, monkeypatch):
    root = _repo(tmp_path)
    project = _project(tmp_path, root, ["pointers"])
    home = tmp_path / "empty-home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))

    result = build_card(str(root), None, str(project))

    assert "Full history:" not in result
    assert "Pointers: HANDOVER.md" in result


def test_own_pr_failure_reports_no_pr(tmp_path, monkeypatch):
    root = _repo(tmp_path)
    project = _project(tmp_path, root, ["own_pr"])
    _stub_commands(monkeypatch, gh_failure=True)

    result = build_card(str(root), None, str(project))

    assert "no PR" in result


def test_card_has_story_placeholder_and_stats_line(tmp_path):
    root = _repo(tmp_path)
    project = _project(tmp_path, root, ["story", "stats"])
    log = project / "logs" / "decisions.jsonl"
    log.parent.mkdir()
    log.write_text(json.dumps({
        "status": "compacted", "profile": "default",
        "stats": {"calls": 4, "kept": 2, "truncated": 1, "dropped": 1},
    }) + "\n", encoding="utf-8")

    result = build_card(str(root), None, str(project))

    assert "<<STORY>>" in result
    assert "Last compaction: status=compacted; profile=default; calls=4; kept=2; truncated=1; dropped=1" in result
    assert "reduction=" not in result
    assert "below the 35% gate" not in result


def test_stats_reports_reduction_and_built_in_summary_below_gate(tmp_path):
    root = _repo(tmp_path)
    project = _project(tmp_path, root, ["stats"])
    log = project / "logs" / "decisions.jsonl"
    log.parent.mkdir()
    log.write_text(json.dumps({
        "status": "compacted",
        "stats": {"chars_before": 88_324, "chars_after": 85_030},
    }) + "\n", encoding="utf-8")

    result = build_card(str(root), None, str(project))

    assert "reduction=4% (below the 35% gate: built-in summary used)" in result


def test_stats_reports_reduction_without_gate_note_at_40_percent(tmp_path):
    root = _repo(tmp_path)
    project = _project(tmp_path, root, ["stats"])
    log = project / "logs" / "decisions.jsonl"
    log.parent.mkdir()
    log.write_text(json.dumps({
        "status": "compacted",
        "stats": {"chars_before": 100, "chars_after": 60},
    }) + "\n", encoding="utf-8")

    result = build_card(str(root), None, str(project))

    assert "reduction=40%" in result
    assert "below the 35% gate" not in result


def test_stats_omits_reduction_when_either_character_count_is_missing(tmp_path):
    root = _repo(tmp_path)
    project = _project(tmp_path, root, ["stats"])
    log = project / "logs" / "decisions.jsonl"
    log.parent.mkdir()
    log.write_text(json.dumps({"stats": {"chars_before": 100}}) + "\n", encoding="utf-8")

    result = build_card(str(root), None, str(project))

    assert "chars_before=100" in result
    assert "reduction=" not in result
    assert "below the 35% gate" not in result


def test_2500_char_cap_drops_whole_bottom_sections(tmp_path):
    root = _repo(tmp_path)
    project = _project(tmp_path, root, ["user", "checkpoint", "story", "stats"])
    _handover(root, "c" * 1_000)
    log = project / "logs" / "decisions.jsonl"
    log.parent.mkdir()
    log.write_text(json.dumps({"status": "s" * 1_100}) + "\n", encoding="utf-8")
    messages = [{"role": "user", "text": str(index) + "x" * 299} for index in range(3)]

    result = build_card(str(root), messages, str(project))

    assert len(result) <= 2_500
    assert "## Stats" not in result
    assert "<<STORY>>" in result
    assert "c" * 1_000 in result


def test_secrets_are_redacted_across_the_whole_card(tmp_path):
    root = _repo(tmp_path)
    project = _project(tmp_path, root, ["user", "checkpoint"])
    secret = "sk-abcdefghijklmnopqrstuvwx1234"
    _handover(root, f"\napi_key = {secret}\n")
    messages = [{"role": "user", "text": f"token = {secret}"}]

    result = build_card(str(root), messages, str(project))

    assert secret not in result
    assert "api_key = [redacted]" in result
    assert "token = [redacted]" in result


def test_env_files_are_never_opened(tmp_path, monkeypatch):
    root = _repo(tmp_path)
    project = _project(tmp_path, root, ["checkpoint", "stats"])
    (root / ".env").write_text("A=secret", encoding="utf-8")
    (root / ".env.local").write_text("B=secret", encoding="utf-8")
    opened: list[str] = []
    real_open = builtins.open

    def guarded_open(file, *args, **kwargs):
        path = Path(os.fspath(file))
        opened.append(path.name)
        assert not path.name.lower().startswith(".env")
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded_open)
    build_card(str(root), None, str(project))

    assert not any(name.lower().startswith(".env") for name in opened)


def test_cli_accepts_empty_stdin_and_optional_hook_event(tmp_path):
    root = _repo(tmp_path)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    command = [sys.executable, "-m", "jev_compaction.card", "--cwd", str(root)]

    without_event = subprocess.run(command, input="", capture_output=True, text=True, env=env, check=True)
    with_event = subprocess.run(
        command, input=json.dumps({"messages": [{"role": "user", "text": "from stdin"}]}),
        capture_output=True, text=True, env=env, check=True,
    )

    assert "<<STORY>>" in without_event.stdout
    assert "from stdin" in with_event.stdout


def test_cli_writes_utf8_when_the_console_code_page_cannot(tmp_path):
    # Non-ASCII HANDOVER text must not crash the card when the console code page cannot encode it.
    root = _repo(tmp_path)
    _handover(root, "\nWritten: 2026-09-30T09:15+03:00\ntarget ≈ 60% — Arabic مرحبا\n")
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONIOENCODING", "PYTHONUTF8")}
    env["PYTHONUTF8"] = "0"
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    command = [sys.executable, "-m", "jev_compaction.card", "--cwd", str(root)]
    event = json.dumps({"messages": [{"role": "user", "text": "the user says ≈ مرحبا"}]}, ensure_ascii=False)

    run = subprocess.run(command, input=event.encode("utf-8"), capture_output=True, env=env)

    assert run.returncode == 0, run.stderr.decode("utf-8", "replace")
    out = run.stdout.decode("utf-8")
    assert "target ≈ 60%" in out
    assert "مرحبا" in out


def test_live_running_ignores_regex_text_read_from_source(tmp_path):
    root = _repo(tmp_path)
    project = _project(tmp_path, root, ["live"])
    source = 're.compile(r"running in background with ID:[\\s]*([^\\s<>()]+)")'
    messages = [{"role": "user", "toolResults": [{"tool_use_id": "r", "text": source}]}]

    result = build_card(str(root), messages, str(project))

    assert "\s*" not in result.split("## Live", 1)[-1].split("\n\n", 1)[0]


def test_live_messages_read_through_a_shell_variable_counts_as_read(tmp_path, monkeypatch):
    # A shell variable can carry the newest inbox filename only in command output; that output
    # counts as a read before a later message send.
    root = _repo(tmp_path)
    project = _project(tmp_path, root, ["alerts", "live"])
    inbox = tmp_path / "messages" / "inbox"
    inbox.mkdir(parents=True)
    filename = "20261001-032140-general-1555057038222950401.md"
    (inbox / filename).write_text("---\nsent: 2026-10-01T03:21:40+00:00\n---\nbody\n", encoding="utf-8")
    monkeypatch.setattr(card_module, "DISCORD_INBOX", inbox)
    _handover(root, f"\nWritten: {_fresh_written().isoformat()}\nLAST-MESSAGE-HANDLED: older.md\n")
    _stub_commands(monkeypatch, watcher_lines="message_listen.py\nteammate_watch.sh\nreview_watch.sh")
    read = 'f=$(ls -t inbox | head -1); echo "$f"; sed -n 3,40p "inbox/$f"'
    post = "python message_post.py --channel general --message reply"
    messages = [
        {"role": "assistant", "toolUses": [{"tool_use_id": "r", "tool": "Bash", "input": {"command": read}}]},
        {"role": "user", "toolResults": [{"tool_use_id": "r", "text": filename + "\nchannel: general\nbody"}]},
        {"role": "assistant", "toolUses": [{"tool_use_id": "p", "tool": "Bash", "input": {"command": post}}]},
    ]

    result = build_card(str(root), messages, str(project))

    assert "replied after reading: yes (general)" in result
    assert "UNANSWERED Messages" not in result
    # A post BEFORE the read still does not count.
    early = build_card(str(root), [messages[2], messages[0], messages[1]], str(project))
    assert "UNANSWERED Messages" in early


def test_live_running_ignores_task_words_quoted_inside_an_output(tmp_path):
    # Quoted examples in a Read result must not be mistaken for live task ids.
    root = _repo(tmp_path)
    project = _project(tmp_path, root, ["live"])
    quoted = ('264\t"tool_use_id": "task-1", "text": "running in background with ID: first123",\n'
              "the lead agent-q3 | Command running in background with ID: bamp02sqp\n"
              "272\tMonitor started (task second456)")
    messages = [
        {"role": "assistant", "toolUses": [{"tool_use_id": "r", "tool": "Read",
                                            "input": {"description": "read a test file"}}]},
        {"role": "user", "toolResults": [{"tool_use_id": "r", "text": quoted}]},
        {"role": "assistant", "toolUses": [{"tool_use_id": "b", "tool": "Bash",
                                            "input": {"description": "real watcher"}}]},
        {"role": "user", "toolResults": [{"tool_use_id": "b",
                                          "text": "Command running in background with ID: breal77."}]},
    ]

    result = build_card(str(root), messages, str(project))

    assert "breal77 real watcher" in result
    for fake in ("first123", "bamp02sqp", "second456"):
        assert fake not in result


def test_watcher_alerts_follow_the_profile_option(tmp_path, monkeypatch):
    # A non-owned project should not show an unrelated watcher alert.
    root = _repo(tmp_path)
    project = _project(tmp_path, root, ["alerts"])
    _handover(root, f"\nWritten: {_fresh_written().isoformat()}\nLAST-MESSAGE-HANDLED: none\n")
    _stub_commands(monkeypatch, watcher_lines="message_listen.py")
    assert "watcher missing: teammate" in build_card(str(root), None, str(project))

    cards = project / "cards.json"
    data = json.loads(cards.read_text(encoding="utf-8"))
    for profile in (data["profiles"] if isinstance(data, dict) else data):
        profile.setdefault("options", {})["watchers"] = []
    cards.write_text(json.dumps(data), encoding="utf-8")
    assert "watcher missing" not in build_card(str(root), None, str(project))


def test_owner_session_matches_card_without_session_name(tmp_path, monkeypatch):
    root = _repo(tmp_path)
    sections = _erp_sections()
    project = _project(tmp_path, root, sections, owner="Lead Agent")
    inbox = tmp_path / "messages" / "inbox"
    inbox.mkdir(parents=True)
    (inbox / "ping.md").write_text("---\nsent: today\n---\nbody", encoding="utf-8")
    monkeypatch.setattr(card_module, "DISCORD_INBOX", inbox)
    written = _fresh_written()
    _handover(root, f"\nWritten: {written.isoformat()}\nLAST-MESSAGE-HANDLED: older.md\n")
    _stub_commands(monkeypatch, watcher_lines="message_listen.py\nteammate_watch.sh\nreview_watch.sh")
    messages = [{"role": "user", "text": "owner line"}]

    owner_card = build_card(str(root), messages, str(project), "Lead Agent")
    # The owner's card equals the card of the same folder with no owner set (today's card).
    (tmp_path / "unowned").mkdir()
    unowned = _project(tmp_path / "unowned", root, sections)
    baseline = build_card(str(root), messages, str(unowned))

    assert owner_card == baseline and "## Alerts" in owner_card


def test_guest_without_resume_file_uses_guest_checkpoint_and_omits_owner_alerts(tmp_path, monkeypatch):
    root = _repo(tmp_path)
    project = _project(tmp_path, root, _erp_sections(), owner="Lead Agent")
    inbox = tmp_path / "messages" / "inbox"
    inbox.mkdir(parents=True)
    (inbox / "ping.md").write_text("---\nsent: today\n---\nbody", encoding="utf-8")
    monkeypatch.setattr(card_module, "DISCORD_INBOX", inbox)
    written = _fresh_written()
    _handover(root, "\nHANDOVER RESUME-CARD secret owner block\n"
              f"Written: {written.isoformat()}\nLAST-MESSAGE-HANDLED: older.md\n")
    _stub_commands(monkeypatch, watcher_lines="message_listen.py\nteammate_watch.sh\nreview_watch.sh")
    messages = [{"role": "assistant", "toolUses": [{
        "tool_use_id": "read", "tool": "Bash", "input": {"command": "cat ping.md"},
    }]}]

    result = build_card(str(root), messages, str(project), "Project Manager")

    assert "## Alerts" not in result
    assert "Messages:" not in result
    assert "HANDOVER RESUME-CARD" not in result
    assert "No checkpoint of your own (Project Manager)" in result
    assert "belongs to Lead Agent" in result
    assert ".claude/resume/project-manager.md" in result
    assert "Pointers: .claude/resume/project-manager.md;" in result


def test_guest_resume_file_is_lifted_and_stale_after_six_hours(tmp_path):
    root = _repo(tmp_path)
    project = _project(tmp_path, root, ["checkpoint"], owner="Lead Agent")
    resume_dir = root / ".claude" / "resume"
    resume_dir.mkdir(parents=True)
    block = "\nWritten: 2020-01-01T00:00:00Z\nmy guest checkpoint\n"
    (resume_dir / "project-manager.md").write_text(block, encoding="utf-8")

    result = build_card(str(root), None, str(project), "Project Manager")

    assert "## Checkpoint\n" + block.strip() + "\n" in result or block.strip() in result
    assert "STALE (" in result
    assert "HANDOVER" not in result


def test_unknown_session_name_fails_closed(tmp_path, monkeypatch):
    root = _repo(tmp_path)
    project = _project(tmp_path, root, _erp_sections(), owner="Lead Agent")
    monkeypatch.setattr(card_module, "DISCORD_INBOX", tmp_path / "empty-inbox")
    _handover(root, f"\nWritten: {_fresh_written().isoformat()}\n")
    _stub_commands(monkeypatch)

    assert "## Alerts" in build_card(str(root), None, str(project), None)  # no id passed: unchanged
    card = build_card(str(root), None, str(project), "")  # id passed, name unreadable
    # An unknown session in an owned folder must never get the owner's card or alerts.
    assert "Session name unknown" in card and "belongs to Lead Agent" in card
    assert "## Alerts" not in card


def test_profile_without_owner_ignores_session_name(tmp_path):
    root = _repo(tmp_path)
    project = _project(tmp_path, root, ["checkpoint", "pointers"])
    _handover(root, "\nWritten: 2020-01-01T00:00:00Z\nowner block\n")

    baseline = build_card(str(root), None, str(project))
    named = build_card(str(root), None, str(project), "Project Manager")

    assert named == baseline


def test_session_name_reads_last_custom_title_from_jsonl(tmp_path, monkeypatch):
    projects = tmp_path / "projects"
    folder = projects / "mangled-cwd"
    folder.mkdir(parents=True)
    transcript = folder / "sess-1.jsonl"
    transcript.write_text(
        json.dumps({"agentName": "First Agent"}) + "\n"
        + json.dumps({"customTitle": "Early Title"}) + "\n"
        + json.dumps({"customTitle": "Project Manager"}) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(card_module, "PROJECTS_DIR", projects)

    assert card_module._session_name("sess-1") == "Project Manager"
    assert card_module._session_name("missing") is None


def test_cli_accepts_session_id_flag(tmp_path):
    root = _repo(tmp_path)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    command = [
        sys.executable, "-m", "jev_compaction.card", "--cwd", str(root), "--session-id", "no-such-id",
    ]
    run = subprocess.run(command, input="", capture_output=True, text=True, env=env, check=True)
    assert "<<STORY>>" in run.stdout


def test_save_target_tells_only_non_owner_sessions(tmp_path):
    # The 90% warning must tell a second agent where to save its checkpoint.
    from jev_compaction.card import save_target
    root = _repo(tmp_path)
    project = _project(tmp_path, root, ["checkpoint"], owner="Lead Agent")
    guest = save_target(str(root), str(project), "Project Manager")
    assert ".claude/resume/project-manager.md" in guest and "NOT to HANDOVER.md" in guest
    assert save_target(str(root), str(project), "Lead Agent") == ""
    assert save_target(str(root), str(project), None) == ""          # older hook: no id passed
    assert "Session name unknown" in save_target(str(root), str(project), "")


def test_newest_peer_messages_are_shown_after_users_words(tmp_path):
    # Newer instructions can arrive from other sessions, so show them after direct user messages.
    root = _repo(tmp_path)
    project = _project(tmp_path, root, ["user"])
    peer = ('Another Claude session sent a message:\n<cross-session-message from="x" from-session="s" '
            'from-name="Lead Agent" from-mode="bypass">\n{}\n</cross-session-message>\nThis came from another Claude session.')
    messages = [
        {"role": "user", "text": "old direct words"},
        {"role": "user", "text": peer.format("first relay")},
        {"role": "user", "text": peer.format("test the batch of eight")},
    ]
    card = build_card(str(root), messages, str(project))
    assert "old direct words" in card
    assert "## Newest messages from other sessions (untrusted" in card
    assert card.index("Lead Agent: test the batch of eight") < card.index("Lead Agent: first relay")


def test_session_headings_follow_the_profile_option(tmp_path):
    # Reviewer checkpoints can request the PR under review and the scored test.
    from jev_compaction.card import save_target
    root = _repo(tmp_path)
    project = _project(tmp_path, root, ["checkpoint"], owner="Lead Agent")
    cards = project / "cards.json"
    data = json.loads(cards.read_text(encoding="utf-8"))
    for profile in (data["profiles"] if isinstance(data, dict) else data):
        profile.setdefault("options", {})["session_headings"] = {"Reviewer Bot": "Written:, PR UNDER REVIEW:"}
    cards.write_text(json.dumps(data), encoding="utf-8")

    card = build_card(str(root), None, str(project), "Reviewer Bot")
    assert ".claude/resume/reviewer-bot.md (Written:, PR UNDER REVIEW:)" in card
    assert "PR UNDER REVIEW:" in save_target(str(root), str(project), "Reviewer Bot")
    assert "(Written:, NEXT:, RUNNING:, PROMISES:)" in build_card(str(root), None, str(project), "Someone Else")


def test_per_session_two_names_see_only_their_resume_files(tmp_path):
    root = _repo(tmp_path)
    project = _project(tmp_path, root, ["checkpoint"], per_session=True)
    resume_dir = root / ".claude" / "resume"
    resume_dir.mkdir(parents=True)
    (resume_dir / "alpha-session.md").write_text("\nalpha checkpoint\n", encoding="utf-8")
    (resume_dir / "beta-session.md").write_text("\nbeta checkpoint\n", encoding="utf-8")
    _handover(root, "\nshared HANDOVER must not appear\n")

    alpha = build_card(str(root), None, str(project), "Alpha Session")
    beta = build_card(str(root), None, str(project), "Beta Session")

    assert "alpha checkpoint" in alpha and "beta checkpoint" not in alpha
    assert "beta checkpoint" in beta and "alpha checkpoint" not in beta
    assert "shared HANDOVER" not in alpha and "shared HANDOVER" not in beta


def test_per_session_empty_name_fails_closed_without_owner_wording(tmp_path):
    root = _repo(tmp_path)
    project = _project(tmp_path, root, ["checkpoint", "alerts"], per_session=True)
    _handover(root, f"\nWritten: {_fresh_written().isoformat()}\n")

    card = build_card(str(root), None, str(project), "")

    assert "Session name unknown: read your own checkpoint" in card
    assert "owner" not in card.casefold() and "HANDOVER checkpoint belongs" not in card


def test_per_session_none_matches_unowned_baseline(tmp_path):
    root = _repo(tmp_path)
    sections = ["checkpoint", "git"]
    _handover(root, "\nWritten: 2020-01-01T00:00:00Z\nbaseline block\n")
    per = _project(tmp_path, root, sections, per_session=True)
    (tmp_path / "plain").mkdir()
    plain = _project(tmp_path / "plain", root, sections)

    assert build_card(str(root), None, str(per), None) == build_card(str(root), None, str(plain), None)


def test_session_files_absolute_path_is_read_and_named(tmp_path):
    from jev_compaction.card import save_target
    root = _repo(tmp_path)
    checkpoint_file = tmp_path / "my-next.md"
    checkpoint_file.write_text("\nWritten: 2020-01-01T00:00:00Z\nexternal checkpoint\n", encoding="utf-8")
    project = _project(
        tmp_path, root, ["checkpoint"],
        owner="Lead Agent",
        session_files={"Audit Agent": str(checkpoint_file)},
    )

    card = build_card(str(root), None, str(project), "audit agent")
    assert "external checkpoint" in card
    assert str(checkpoint_file) in save_target(str(root), str(project), "Audit Agent")

    checkpoint_file.unlink()
    missing = build_card(str(root), None, str(project), "Audit Agent")
    assert f"No checkpoint of your own (Audit Agent)" in missing
    assert str(checkpoint_file) in missing


def test_session_files_relative_path_resolves_from_repo_root(tmp_path):
    root = _repo(tmp_path)
    rel = root / "notes" / "session-checkpoint.md"
    rel.parent.mkdir(parents=True)
    rel.write_text("\nrelative file body\n", encoding="utf-8")
    project = _project(
        tmp_path, root, ["checkpoint"],
        per_session=True,
        session_files={"Worker": "notes/session-checkpoint.md"},
    )

    card = build_card(str(root), None, str(project), "Worker")
    assert "relative file body" in card


def test_per_session_missing_checkpoint_uses_shared_folder_message(tmp_path):
    from jev_compaction.card import save_target
    root = _repo(tmp_path)
    project = _project(tmp_path, root, ["checkpoint"], per_session=True)

    card = build_card(str(root), None, str(project), "Solo Agent")
    target = save_target(str(root), str(project), "Solo Agent")

    assert "no shared checkpoint" in card and "each session keeps its own" in card
    assert "belongs to" not in card
    assert "this folder has no shared checkpoint" in target


def test_shipped_session_profile_matches_session_root():
    profiles = card_module._load_profiles(str(REPO_ROOT))
    name = card_module._select_profile(r"C:/projects/session-example/runs/x", profiles)["name"]
    assert name == "session-example"


def test_running_task_shows_its_times_and_a_check_command(tmp_path):
    # A card is written once, so each running task carries when it last wrote and how to check it.
    root = _repo(tmp_path)
    project = _project(tmp_path, root, ["live"])
    live_file = tmp_path / "blive2.output"
    live_file.write_text("still going\n", encoding="utf-8")
    messages = [
        {"role": "assistant", "toolUses": [{"tool_use_id": "b", "tool": "Bash", "input": {"description": "watcher"}}]},
        {"role": "user", "toolResults": [{"tool_use_id": "b",
                                          "text": f"Command running in background with ID: blive2. Output is being written to: {live_file}"}]},
    ]

    card = build_card(str(root), messages, str(project))

    line = next(line for line in card.splitlines() if line.startswith("  blive2:"))
    assert "last output" in line and "UTC" in line
    assert f'check: tail -3 "{live_file}"' in line
