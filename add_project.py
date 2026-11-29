"""Turn Khulasa (Jev compaction) on or off for a project folder.

Double-click ADD-PROJECT.cmd, or run:  python add_project.py [folder] [--remove] [--list]
With no folder it opens a folder picker (or asks in the console).

It adds the folder to both `onlyUnder` and `featuresUnder` in plugin/.claude-plugin/plugin.json and
`featuresUnder` in plugin/hooks/levels.ts (they must stay equal), checks them with the plugin test,
and commits the two files. New sessions in that folder then get the 90% warning, compaction at 95%,
the resume card and auto-resume. Restart the Claude desktop app if an open session should pick it up.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "plugin" / ".claude-plugin" / "plugin.json"
LEVELS = ROOT / "plugin" / "hooks" / "levels.ts"
FEATURES = re.compile(r"(featuresUnder:\s*')([^']*)(')")


def _normal(folder: str) -> str:
    return str(Path(folder.strip().strip('"')).resolve()).replace("\\", "/").rstrip("/")


def _pick_folder() -> str:
    try:
        import tkinter
        from tkinter import filedialog
        window = tkinter.Tk()
        window.withdraw()
        window.attributes("-topmost", True)
        chosen = filedialog.askdirectory(title="Choose the project folder for Khulasa compaction")
        window.destroy()
        if chosen:
            return chosen
    except Exception:
        pass
    return input("Project folder (paste the full path): ")


def _roots(value: str) -> list[str]:
    return [part for part in value.split(";") if part.strip()]


def _same(a: str, b: str) -> bool:
    return a.casefold() == b.casefold()


def main(argv: list[str]) -> int:
    remove = "--remove" in argv
    args = [arg for arg in argv if not arg.startswith("--")]
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    config = manifest["userConfig"]
    current = _roots(config["onlyUnder"]["default"])
    if "--list" in argv:
        print("Khulasa is on for:\n  " + "\n  ".join(current))
        return 0

    folder = _normal(args[0] if args else _pick_folder())
    if not folder or not Path(folder).is_dir():
        print(f"Not a folder: {folder!r}. Nothing changed.")
        return 1
    present = any(_same(folder, root) for root in current)
    if present != remove:
        print(f"{folder} is {'already on' if present else 'not on the list'}. Nothing changed.")
        return 0

    # The plugin runs the Python code from this repo: point it here on every change.
    config["projectDir"]["default"] = str(ROOT).replace("\\", "/")
    for key in ("onlyUnder", "featuresUnder"):
        roots = [root for root in _roots(config[key]["default"]) if not _same(root, folder)]
        config[key]["default"] = ";".join(roots if remove else [*roots, folder])
    levels = LEVELS.read_text(encoding="utf-8")
    if not FEATURES.search(levels):
        print("levels.ts has no featuresUnder line. Nothing changed.")
        return 1
    new_levels = FEATURES.sub(lambda m: m.group(1) + config["featuresUnder"]["default"] + m.group(3), levels, count=1)

    old_manifest_text = MANIFEST.read_text(encoding="utf-8")
    MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    LEVELS.write_text(new_levels, encoding="utf-8")
    check = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_plugin_levels.py"],
                           cwd=ROOT, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if check.returncode != 0:
        MANIFEST.write_text(old_manifest_text, encoding="utf-8")
        LEVELS.write_text(levels, encoding="utf-8")
        print("The settings check failed, so both files were put back. Nothing changed.\n" + check.stdout[-800:])
        return 1

    action = "Remove" if remove else "Add"
    subprocess.run(["git", "add", str(MANIFEST), str(LEVELS)], cwd=ROOT, capture_output=True)
    subprocess.run(["git", "commit", "-q", "-m", f"{action} {folder} for Khulasa compaction"], cwd=ROOT, capture_output=True)
    print(f"Done: Khulasa is {'OFF' if remove else 'ON'} for {folder}")
    print("New sessions in that folder use it. Restart the Claude desktop app for sessions already open.")
    if not remove:
        print("Optional: add the 'Compaction checkpoint' section from this repo's CLAUDE.md to that project's"
              " CLAUDE.md, so its sessions save their work when the 90% warning appears.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
