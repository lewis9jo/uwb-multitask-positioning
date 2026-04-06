param(
    [string]$OutputRoot = "C:\Users\aarowin\Desktop\project\new_bench_03\3_output\runs\paper_compare_602020",
    [string]$Seeds = "42,43,44,45,46",
    [string]$Models = "",
    [string]$ProgressStyle = "sakura",
    [string]$SakuraTitle = "Paper Compare 60/20/20",
    [switch]$ForceData
)

$cmd = @(
    "-m", "new_bench_03.runner.run_paper_compare_602020",
    "--output-root", $OutputRoot,
    "--seeds", $Seeds,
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
