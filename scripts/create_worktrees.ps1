param([string]$BaseBranch = "")
$ErrorActionPreference = "Stop"
if ([string]::IsNullOrWhiteSpace($BaseBranch)) {
    throw "Supply -BaseBranch with the reviewed local ref or commit."
}
# This helper creates new v14 branches from an explicitly reviewed local ref.
$ScriptRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RootOutput = @(& git -C $ScriptRoot rev-parse --show-toplevel)
if ($LASTEXITCODE -ne 0) { throw "Cannot locate the repository containing this script." }
$Root = $RootOutput[0].Trim()
$BaseOutput = @(& git -C $Root rev-parse --verify --end-of-options "${BaseBranch}^{commit}")
if ($LASTEXITCODE -ne 0) { throw "Base ref does not identify a local commit: $BaseBranch" }
$BaseCommit = $BaseOutput[0].Trim()
$WorktreeRoot = Join-Path (Split-Path -Parent $Root) "energy-v14-worktrees"
$Projects = @("device", "market", "signal", "physical", "twin")
foreach ($Project in $Projects) {
    & git -C $Root show-ref --verify --quiet "refs/heads/v14/$Project"
    if ($LASTEXITCODE -eq 0) { throw "Branch already exists: v14/$Project" }
    if ($LASTEXITCODE -ne 1) { throw "Cannot check branch: v14/$Project" }
    $Destination = Join-Path $WorktreeRoot $Project
    if (Test-Path -LiteralPath $Destination) { throw "Worktree destination already exists: $Destination" }
}
foreach ($Project in $Projects) {
    $Destination = Join-Path $WorktreeRoot $Project
    & git -C $Root worktree add -b "v14/$Project" $Destination $BaseCommit
    if ($LASTEXITCODE -ne 0) { throw "Worktree creation failed for $Project. Inspect git worktree list before retrying." }
}
& git -C $Root worktree list
if ($LASTEXITCODE -ne 0) { throw "Cannot list the resulting worktrees." }
