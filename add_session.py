"""Put a Claude session under Khulasa compaction by its name.

Double-click ADD-SESSION.cmd, or run:  python add_session.py ["Session name"]
It finds the session's transcript by its title, takes the folder it works in (the git root when
there is one), turns Khulasa on for that folder (add_project.py), and prints where that session
keeps its own checkpoint. Every session gets the common card: the user's last words, newest messages
from other sessions, its running tasks, its own checkpoint file, git state and a short story.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECTS = Path.home() / ".claude" / "projects"
sys.path.insert(0, str(ROOT))

import add_project  # noqa: E402


def _last_value(path: Path, key: str, first: bool = False) -> str | None:
    marker = f'"{key}":"'
    value = None
    try:
        with path.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if marker in line:
                    try:
                        found = json.loads(line).get(key)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(found, str) and found:
                        value = found
                        if first:
                            break
    except OSError:
        return None
    return value


def find_session(name: str) -> tuple[Path, str] | None:
    """Newest transcript whose latest title is `name` (case-insensitive), and its working folder."""
    wanted = name.strip().casefold()
    hits = []
    for path in PROJECTS.glob("*/*.jsonl"):
        title = _last_value(path, "customTitle") or _last_value(path, "agentName")
        if title and title.casefold() == wanted:
            hits.append(path)
    for path in sorted(hits, key=lambda item: item.stat().st_mtime, reverse=True):
        cwd = _last_value(path, "cwd", first=True)  # the folder it started in; agents cd around later
        if cwd:
            return path, cwd
    return None


def project_folder(cwd: str) -> str:
    run = subprocess.run(["git", "-C", cwd, "rev-parse", "--show-toplevel"],
                         capture_output=True, text=True, stdin=subprocess.DEVNULL)
    top = run.stdout.strip() if run.returncode == 0 else ""
    return top or cwd


def _covered(folder: str, roots: list[str]) -> bool:
    folder = folder.replace("\\", "/").rstrip("/").casefold()
    return any(folder == root.casefold() or folder.startswith(root.rstrip("/").casefold() + "/") for root in roots)


def main(argv: list[str]) -> int:
    name = " ".join(argv).strip() or input("Session name (as shown in the Claude sidebar): ").strip()
    if not name:
        print("No session name given. Nothing changed.")
        return 1
    found = find_session(name)
    if found is None:
        print(f"No session titled {name!r} was found under {PROJECTS}. Check the exact name. Nothing changed.")
        return 1
    transcript, cwd = found
    folder = project_folder(cwd).replace("\\", "/").rstrip("/")
    manifest = json.loads(add_project.MANIFEST.read_text(encoding="utf-8"))
    roots = add_project._roots(manifest["userConfig"]["onlyUnder"]["default"])
    if _covered(folder, roots):
        print(f"{name}: already under Khulasa (folder {folder}).")
    else:
        result = add_project.main([folder])
        if result != 0:
            return result
    target = subprocess.run(
        [sys.executable, "-m", "jev_compaction.card", "--cwd", cwd, "--session-id", transcript.stem, "--save-target"],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", stdin=subprocess.DEVNULL,
    ).stdout.strip()
    print(f"Session: {name}  (transcript {transcript.name})")
    print(f"Checkpoint: {target or 'the HANDOVER.md RESUME-CARD block of its folder (this session owns it)'}")
    print("Restart the Claude desktop app once so open sessions load it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
