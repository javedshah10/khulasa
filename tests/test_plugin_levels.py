"""plugin.json level defaults must equal plugin/hooks/levels.ts (the hook tests check levels.ts)."""
import json
import re
from pathlib import Path

PLUGIN = Path(__file__).resolve().parents[1] / "plugin"


def test_plugin_json_defaults_equal_levels_ts():
    manifest = json.loads((PLUGIN / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    levels_ts = (PLUGIN / "hooks" / "levels.ts").read_text(encoding="utf-8")
    levels = {key: float(value) for key, value in re.findall(r"(\w+):\s*([\d.]+),", levels_ts)}

    assert set(levels) == {"warnAtPercent", "autoCompactAtPercent", "minReductionRatio"}
    for key, value in levels.items():
        assert float(manifest["userConfig"][key]["default"]) == value, key


def test_plugin_json_features_under_equals_levels_ts():
    manifest = json.loads((PLUGIN / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    levels_ts = (PLUGIN / "hooks" / "levels.ts").read_text(encoding="utf-8")
    match = re.search(r"featuresUnder:\s*'([^']*)'", levels_ts)

    assert match, "featuresUnder missing from levels.ts"
    assert manifest["userConfig"]["featuresUnder"]["default"] == match.group(1)
    assert manifest["userConfig"]["onlyUnder"]["default"] == match.group(1)
    assert manifest["userConfig"]["projectDir"]["default"]  # placeholder until add_project.py sets this repo
    assert "absolute path to this repo" in manifest["userConfig"]["projectDir"]["description"].lower()
