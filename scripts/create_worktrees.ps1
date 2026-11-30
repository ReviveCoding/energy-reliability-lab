param([string]$BaseBranch = "main")
$ErrorActionPreference = "Stop"
$Root = (git rev-parse --show-toplevel).Trim()
$Parent = Split-Path -Parent $Root
$items = @(
  @{Branch="v14/device"; Path="$Parent\energy-v14-device"},
  @{Branch="v14/market"; Path="$Parent\energy-v14-market"},
  @{Branch="v14/signal"; Path="$Parent\energy-v14-signal"},
  @{Branch="v14/physical"; Path="$Parent\energy-v14-physical"},
  @{Branch="v14/twin"; Path="$Parent\energy-v14-twin"}
)
foreach ($x in $items) { git worktree add -b $x.Branch $x.Path $BaseBranch }
git worktree list
