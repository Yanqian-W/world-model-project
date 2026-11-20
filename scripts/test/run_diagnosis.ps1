# Start the failure diagnosis as a detached background process (survives closing the terminal / VS Code).
# Finished episodes are skipped, so it is safe to run this again after an interruption.
#   Start:    powershell -ExecutionPolicy Bypass -File scripts\test\run_diagnosis.ps1
#   Progress: powershell -ExecutionPolicy Bypass -File scripts\test\run_diagnosis.ps1 -Status
#   Stop:     powershell -ExecutionPolicy Bypass -File scripts\test\run_diagnosis.ps1 -Stop
param([int]$Scenes = 15, [int]$Workers = 2, [string]$Out = "outputs/diagnosis/goal-c16", [switch]$Status, [switch]$Stop)

$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location $root
$log = Join-Path $Out "run.log"
$pidFile = Join-Path $Out "run.pid"

function Get-Run {
    if (Test-Path $pidFile) { Get-Process -Id (Get-Content $pidFile) -ErrorAction SilentlyContinue }
}

if ($Status) {
    $done = @(Get-ChildItem (Join-Path $Out "episodes") -Filter *.json -ErrorAction SilentlyContinue).Count
    $state = "stopped"
    if (Get-Run) { $state = "running" }
    "$done / $Scenes episodes finished, process $state"
    if (Test-Path $log) { Get-Content $log -Tail 3 }
    exit
}
if ($Stop) {
    $run = Get-Run
    if ($run) {
        $all = Get-CimInstance Win32_Process
        $ids = @($run.Id)
        do {
            $new = @($all | Where-Object { $ids -contains $_.ParentProcessId -and $ids -notcontains $_.ProcessId } | ForEach-Object { $_.ProcessId })
            $ids += $new
        } while ($new.Count)
        $ids | ForEach-Object { Stop-Process -Id $_ -Force -ErrorAction SilentlyContinue }
        "stopped $($ids.Count) processes"
    } else { "not running" }
    exit
}
if (Get-Run) { "already running (pid $(Get-Content $pidFile))"; exit }

New-Item -ItemType Directory -Force $Out | Out-Null
$py = Join-Path $root ".venv\Scripts\python.exe"
$cmd = "`"$py`" scripts/test/diagnose_failures.py --scenes $Scenes --workers $Workers --precision fp32 --out $Out >> `"$log`" 2>&1"
$p = Start-Process cmd.exe -ArgumentList "/c `"$cmd`"" -WorkingDirectory $root -WindowStyle Hidden -PassThru
$p.Id | Set-Content $pidFile
"started (pid $($p.Id)); log: $log"
