# If Claude breaks: recovery

This repo's recovery scripts update `~/.claude/settings.json` and the hook setting in this repo. They do not modify the Claude app itself.

## Step 1: one click (works with Claude closed)
1. Open this repo's `recovery/` folder.
2. Double-click **RESTORE.cmd**.
3. Close every Claude window, then open Claude again.

What it does:
- Restores the last known-good `settings.json`. The broken file is kept as `settings.json.broken-<time>`.
- Removes this repo's hook setting from `.claude/settings.json`.
- Creates `~/.claude/jev-compaction.off`. While this file exists, the hook does nothing and Claude uses its built-in summary.

## Step 2: if Claude still will not start
- Rename `~/.claude/settings.json` to `settings.json.off`. Claude then starts with default settings.
- If the app itself will not open, reinstall Claude Desktop. Project files and Git history remain on disk.

## Turning compaction back on
Delete `~/.claude/jev-compaction.off` and open a new session.

## Keeping the snapshot fresh
After any settings change you are happy with, double-click **SAVE-GOOD.cmd**. It refuses to save a broken file.

## Code
All project code is in Git. `git log` shows every version, and any commit can be restored.
