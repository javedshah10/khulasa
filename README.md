# Khulasa: compaction for Claude Code that keeps what matters

When a Claude Code session fills its context window, it squeezes the history into a short summary, and the agent loses details it still needs: which PR it merged, the last test count, what the user approved. Khulasa (Arabic for "the essence") is a function-hook plugin that compacts the history instead of summarising it away.

It also ships **Dalil** ("the guide"), a fast "where is X?" search over a repository.

## What it does
- At 90% of the auto-compact window, the session gets a warning and saves its own checkpoint.
- At 95% it compacts. The newest calls stay whole. Older tool calls go into one "Earlier work digest" that keeps their key lines once, with a pointer to the full transcript per call.
- It always keeps the user's words, messages to and from other sessions, commands that changed state, test counts and task ids.
- A file the session wrote or read becomes a "re-read <path>" pointer only when a hash check shows the file on disk still matches.
- After compaction, each session gets its own resume card: the user's last words, the newest messages from other sessions, its running tasks (each with its start time, last output time and a check command), its own checkpoint, git state and a short story of the current task. Then it resumes by itself.
- Jev (TypeSafe's scoring model) ranks which old outputs still matter. When Jev is unreachable, every call gets a neutral score and the rules decide alone.
- If a compaction would save under 35%, or anything fails, Claude Code's built-in summary runs instead, so a session never breaks.

## Results
Measured by replaying two real multi-agent sessions and asking 33 questions with known answers, graded blind:

| | Built-in summary | Khulasa |
|---|---|---|
| Context reduction | about 95% | 60 to 66% |
| Questions answered correctly | 12 of 33 | 29 of 33, none wrong |

Thirty-three questions from two sessions is a small sample.

## Requirements
- Claude Code 2.1.274 or later with function hooks enabled.
- Python 3.10+ on PATH (the hook runs the Python core).
- A Jev key, optional: `TYPESAFE_API_KEY`, or `OPENROUTER_API_KEY`, or a key file at `~/.codex/openrouter_key`. Without a key the rules alone are used.

## Install
1. Clone this repo.
2. Run `recovery/SAVE-GOOD.cmd` once, so `recovery/RESTORE.cmd` can put your settings back.
3. In your user-level `~/.claude/settings.json`, add to `env`:
   - `"CLAUDE_CODE_ENABLE_FUNCTION_HOOKS": "1"`
   - `"CLAUDE_CODE_PLUGIN_DIRS": "<path to this repo>/plugin"`
4. Turn it on for a project: double-click `ADD-PROJECT.cmd` and pick the folder, or `ADD-SESSION.cmd` and type a session's name as the sidebar shows it. Both also point the plugin at this repo.
5. Add the text of `CLAUDE-SNIPPET.md` to that project's `CLAUDE.md`, so its sessions act on the warning.
6. Restart Claude Code.

The shipped defaults point at example folders under `C:/projects/`, so nothing runs until you add your own.

## Platforms
- **Windows:** built and used daily on Windows 11.
- **Claude Code desktop app and terminal CLI:** used daily in the desktop app. In the terminal CLI the plugin loads and compaction runs through it (checked with a short session); a long CLI session has not been tested yet.
- **Linux and macOS:** the Python core and its tests also run on Linux (checked under WSL). The plugin itself has not yet been tried in a live Linux or macOS Claude Code session. Differences:
  - set the plugin option `python` to `python3` if `python` is not on your PATH;
  - run `python3 add_project.py` and `python3 add_session.py` instead of the `.cmd` launchers;
  - `recovery/RESTORE.cmd` is Windows only; elsewhere, create `~/.claude/jev-compaction.off` to switch the hook off.

## Control
- **Off switch:** create `~/.claude/jev-compaction.off`. The hook then does nothing.
- **Full restore:** `recovery/RESTORE.cmd`. See `RECOVERY.md`.
- **Per-session cards:** `cards.json`. A folder can have an `owner` (that session keeps `HANDOVER.md`'s RESUME-CARD block; other sessions write `.claude/resume/<session>.md`), or be `per_session`. `session_files` and `session_headings` set a custom checkpoint file or headings for one session.
- **Pins:** `pins.json` lists paths and patterns that are never trimmed.

## Dalil
Ask where something is and get the top 3 files, with the matching functions and line numbers, in a few seconds:

    PYTHONPATH="<this repo>" python -m dalil "Where is an email address validated?" --root <repo>

It is read-only and never opens secret files. It says NO STRONG MATCH when no file clearly wins.

## Tests
    python -m pytest -q
    claude plugin test plugin

## License
MIT. See `LICENSE`.
