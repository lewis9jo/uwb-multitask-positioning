param(
    [string]$OutputRoot = "C:\Users\aarowin\Desktop\project\new_bench_03\3_output\runs\proposed_v2_noattention_classroom",
    [string]$Seeds = "42,43,44,45,46",
    [switch]$ForceData
)

$cmd = @(
    "-m", "new_bench_03.runner.run_proposed_v2_noattention_classroom",
    "--output-root", $OutputRoot,
    "--seeds", $Seeds
)

if ($ForceData) {
    $cmd += "--force-data"
}

python @cmd
