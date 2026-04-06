param(
    [string]$OutputRoot = "C:\Users\aarowin\Desktop\project\new_bench_03\3_output\runs\paper_compare_701515",
    [string]$Seeds = "42,43,44,45,46",
    [string]$ModelGroup = "paper_small",
    [string]$Models = "",
    [string]$ProgressStyle = "sakura",
    [string]$SakuraTitle = "Paper Compare 70/15/15",
    [switch]$ForceData
)

$cmd = @(
    "-m", "new_bench_03.runner.run_paper_compare_701515",
    "--output-root", $OutputRoot,
    "--seeds", $Seeds,
    "--model-group", $ModelGroup,
    "--progress-style", $ProgressStyle,
    "--sakura-title", $SakuraTitle
)

if ($Models) {
    $cmd += @("--models", $Models)
}

if ($ForceData) {
    $cmd += "--force-data"
}

python @cmd
