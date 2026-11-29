"""Env-var lines do not protect command lines; old task notices shrink; user words stay verbatim."""
from jev_compaction.core import DEFAULT_VALUE_PATTERNS, Config, compact


def use(call_id, command):
    return {"type": "tool_use", "id": call_id, "name": "Bash", "input": {"command": command}}


def result(call_id, content):
    return {"type": "tool_result", "tool_use_id": call_id, "content": content}


def ask(state, questions):
    return {"answers": {name: {"noul": 0.5} for name in questions}}


def history(n_calls, command, extra_user=None):
    messages = [{"role": "user", "content": "begin"}]
    for index in range(n_calls):
        messages.append({"role": "assistant", "content": [use(f"c{index}", command)]})
        messages.append({"role": "user", "content": [result(f"c{index}", "ok")]})
        if extra_user and index == 0:
            messages.extend(extra_user)
    messages.append({"role": "assistant", "content": "done"})
    return messages


def digest_text(compacted):
    return next(m["content"] for m in compacted.messages
                if isinstance(m.get("content"), str)
                and m["content"].startswith("[Earlier work digest"))


def test_env_var_lines_do_not_keep_an_old_command_whole():
    body = [f'Q{index}=$(powershell -Command "$HOME_DIR") && echo "$SOME_VAR_{index}"' for index in range(30)]
    command = "\n".join(["cd /repo", *body, "git push origin main"])
    config = Config(mode="budget", keep_recent=0, fresh_calls=0, pin_patterns=DEFAULT_VALUE_PATTERNS)

    # Old calls are digest entries now (design change): the digest lists a command's protected lines,
    # and the env-var lines are still not protected.
    out = digest_text(compact(history(3, command), config, ask))

    assert "- c0 Bash: cd /repo" in out
    assert out.count("git push origin main") == 1  # state-change line still protected, at its newest call
    assert "Q5=" not in out                       # env-var lines are not protected any more
    assert len(out) < len(command)


def test_old_task_notification_keeps_id_status_summary_and_user_words_stay():
    notice = ("<task-notification>\n<task-id>b123</task-id>\n<tool-use-id>t</tool-use-id>\n"
              "<output-file>/workspace/x/b123.output</output-file>\n<status>completed</status>\n"
              "<summary>Watcher finished</summary>\n" + "detail line\n" * 40 + "</task-notification>")
    words = "yes to both, add it to CLAUDE.md " + "x" * 300
    extra = [{"role": "user", "content": notice}, {"role": "user", "content": words}]
    config = Config(mode="budget", keep_recent=1, fresh_calls=0, keep_last_text_messages=2)

    compacted = compact(history(8, "echo hi", extra_user=extra), config, ask)
    texts = [m["content"] for m in compacted.messages if m["role"] == "user" and isinstance(m["content"], str)]

    compact_notice = next(t for t in texts if t.startswith("<task-notification>"))
    assert "<task-id>b123</task-id>" in compact_notice and "<status>completed</status>" in compact_notice
    assert "<summary>Watcher finished</summary>" in compact_notice and "detail line" not in compact_notice
    assert words in texts
