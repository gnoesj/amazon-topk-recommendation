# [V13] 실행 감시: RAM 또는 디스크(저장소가 있는 드라이브) 사용률이 95% 이상이면 V13 파이썬 프로세스를 종료한다.
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts/V13_FreedomRCandidates/watchdog_95.ps1
# 본 실행(run_v13.py)과 별도 창에서 띄운다. 10초마다 확인, 10분마다 기록 (outputs/V13/logs/watchdog.log).
# 종료되면 해당 단계가 실패로 끝나고, 원인을 해결한 뒤 run_v13.py를 다시 실행하면 이어서 진행한다.
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$logDir = Join-Path $root "outputs\V13\logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$wlog = Join-Path $logDir "watchdog.log"
$drive = (Get-Item $root).PSDrive.Name
$limit = 95.0
$peakRam = 0.0; $peakDisk = 0.0; $n = 0
function Write-Line($msg) { Add-Content -Path $wlog -Value ("{0} {1}" -f (Get-Date -Format "MM-dd HH:mm:ss"), $msg) -Encoding utf8 }
Write-Line "watchdog start (limit $limit%, drive $drive)"
while ($true) {
    $os = Get-CimInstance Win32_OperatingSystem
    $ram = 100.0 * (1 - $os.FreePhysicalMemory / $os.TotalVisibleMemorySize)
    $d = Get-PSDrive $drive
    $disk = 100.0 * $d.Used / ($d.Used + $d.Free)
    if ($ram -gt $peakRam) { $peakRam = $ram }
    if ($disk -gt $peakDisk) { $peakDisk = $disk }
    if ($ram -ge $limit -or $disk -ge $limit) {
        $procs = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match "V13_FreedomRCandidates" }
        foreach ($pr in $procs) { Stop-Process -Id $pr.ProcessId -Force -ErrorAction SilentlyContinue }
        Write-Line "limit exceeded: RAM $([math]::Round($ram,1))%, disk $([math]::Round($disk,1))% -> stopped $(@($procs).Count) process(es)"
        break
    }
    $n++
    if ($n % 60 -eq 0) { Write-Line "RAM $([math]::Round($ram,1))% (max $([math]::Round($peakRam,1))%), disk $([math]::Round($disk,1))% (max $([math]::Round($peakDisk,1))%)" }
    Start-Sleep -Seconds 10
}
