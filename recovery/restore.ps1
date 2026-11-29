# Put Claude Code back to the last known-good settings and switch Jev compaction off.
# Works with Claude closed. Touches only ~/.claude/settings.json and one off-switch file,
# never the Claude app itself. Run through RESTORE.cmd, or SAVE-GOOD.cmd to take a new snapshot.
param([switch]$SaveGood)
$ErrorActionPreference = 'Stop'
$claude = Join-Path $env:USERPROFILE '.claude'
$live = Join-Path $claude 'settings.json'
$good = Join-Path $PSScriptRoot 'settings.known-good.json'
$off = Join-Path $claude 'jev-compaction.off'
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'

if ($SaveGood) {
    Get-Content -Raw $live | ConvertFrom-Json | Out-Null  # refuse to snapshot broken JSON
    Copy-Item $live $good -Force
    Write-Host "Saved current settings as known-good: $good"
    exit 0
}

if (-not (Test-Path $good)) { throw "No known-good copy at $good" }
if (Test-Path $live) { Copy-Item $live "$live.broken-$stamp" }
Copy-Item $good $live -Force
New-Item -ItemType File -Force $off | Out-Null

# Undo the trial install: this project's settings switch the hook on for its own sessions only.
$project = Join-Path (Split-Path $PSScriptRoot) '.claude\settings.json'
if (Test-Path $project) {
    $settings = Get-Content -Raw $project | ConvertFrom-Json
    if ($settings.env) {
        Copy-Item $project "$project.broken-$stamp"
        $settings.env.PSObject.Properties.Remove('CLAUDE_CODE_ENABLE_FUNCTION_HOOKS')
        $settings.env.PSObject.Properties.Remove('CLAUDE_CODE_PLUGIN_DIRS')
        $settings | ConvertTo-Json -Depth 20 | Set-Content -Encoding utf8 $project
        Write-Host "Removed the Jev hook switch from this project's settings."
    }
}
Write-Host "Restored settings.json from the known-good copy."
Write-Host "The old one is kept as settings.json.broken-$stamp"
Write-Host "Jev compaction is OFF ($off exists)."
Write-Host "Now close every Claude window and open Claude again."
