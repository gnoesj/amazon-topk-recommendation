# [V12] 실행 감시 (11/21 권영훈 요청): RAM 또는 C: 디스크 사용률이 95% 이상이면 이 폴더의 파이썬 프로세스를 종료한다.
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts/V12_L3AEQwenCandidates/watchdog_95.ps1
# RAM 사용률 = 1 − (Win32_OperatingSystem.FreePhysicalMemory / 전체) — 작업 관리자 "사용 중"과 같은 값 (Available MBytes와 일치 확인).
# 10초마다 확인, 10분마다 현재·최대값 기록. 실제 실행에서 최종 학습 1차 시도를 RAM 97%에서 종료함 (README 3-6절).
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$out = Join-Path $root "outputs"
$wlog = Join-Path $out "V12_watchdog.log"
$plog = Join-Path $out "V12_pipeline.log"
$limit = 95.0
$peakRam = 0.0; $peakDisk = 0.0; $n = 0
function Write-Line($msg) { Add-Content -Path $wlog -Value ("{0} {1}" -f (Get-Date -Format "HH:mm:ss"), $msg) -Encoding utf8 }
Write-Line "watchdog start (limit $limit%)"
while ($true) {
    $os = Get-CimInstance Win32_OperatingSystem
    $ram = 100.0 * (1 - $os.FreePhysicalMemory / $os.TotalVisibleMemorySize)
    $d = Get-PSDrive C
    $disk = 100.0 * $d.Used / ($d.Used + $d.Free)
    if ($ram -gt $peakRam) { $peakRam = $ram }
    if ($disk -gt $peakDisk) { $peakDisk = $disk }
    if ($ram -ge $limit -or $disk -ge $limit) {
        $procs = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match "V12_L3AEQwenCandidates" }
        foreach ($pr in $procs) { Stop-Process -Id $pr.ProcessId -Force -ErrorAction SilentlyContinue }
        $msg = "limit exceeded: RAM $([math]::Round($ram,1))%, disk $([math]::Round($disk,1))% -> stopped $(@($procs).Count) process(es)"
        Write-Line $msg
        Add-Content -Path $plog -Value ("{0} === watchdog: {1}" -f (Get-Date -Format "HH:mm:ss"), $msg) -Encoding utf8 -ErrorAction SilentlyContinue
        break
    }
    $n++
    if ($n % 60 -eq 0) { Write-Line "RAM $([math]::Round($ram,1))% (max $([math]::Round($peakRam,1))%), disk $([math]::Round($disk,1))% (max $([math]::Round($peakDisk,1))%)" }
    Start-Sleep -Seconds 10
}
