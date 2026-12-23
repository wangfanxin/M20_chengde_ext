@echo off
chcp 65001 >nul
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$env:SSH_ASKPASS='D:\orin_detect_fire\tools\orin_askpass.cmd'; $env:SSH_ASKPASS_REQUIRE='force'; $env:DISPLAY='1'; " ^
  "foreach ($ip in @('192.168.110.49','10.21.31.50')) { if (Test-Connection -ComputerName $ip -Count 1 -Quiet) { ssh -o StrictHostKeyChecking=accept-new -o ConnectTimeout=4 orin1234@$ip 'kill $(pgrep -f thermal_web_server.py) 2>/dev/null || true' ; break } }; " ^
  "$env:SSH_ASKPASS='D:\M20pro_fire_ext\tools\m20_askpass.cmd'; " ^
  "if (Test-Connection -ComputerName '192.168.110.84' -Count 1 -Quiet) { ssh -o StrictHostKeyChecking=accept-new -o ConnectTimeout=4 -J user@192.168.110.84 user@10.21.31.104 'docker exec scan_planner_m20pro pkill -f m20_aim_bridge.py 2>/dev/null || true' }; " ^
  "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*win_dataset_saver.ps1*' -and $_.ProcessId -ne $PID } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }; " ^
  "Write-Host '[OK] 已关闭火源识别控制台全部后台服务 (:8095 / :8096 / :9110)' -ForegroundColor Green; Start-Sleep -Seconds 2"
