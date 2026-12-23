<#
.SYNOPSIS
  一键双击启动「火源识别控制台」（统一整合 ① 采集 / ② 标定 / ③ 3D测距与一键灭火）
  自动确保 GOS 对准桥接 (:9110)、Orin 网页服务 (:8095)、本机落盘服务 (:8096) 全部就绪并弹出浏览器。
#>
param([switch]$NoBrowser)
$ErrorActionPreference = "SilentlyContinue"
[System.Net.WebRequest]::DefaultWebProxy = $null

$root = $PSScriptRoot
$orinAsk = Join-Path $root "tools\orin_askpass.cmd"
if (-not (Test-Path $orinAsk)) {
  New-Item -ItemType Directory -Force -Path (Split-Path $orinAsk) | Out-Null
  Set-Content -Path $orinAsk -Value "@echo 1234" -Encoding Ascii
}
$m20Ask = "D:\M20pro_fire_ext\tools\m20_askpass.cmd"
if (-not (Test-Path $m20Ask)) {
  New-Item -ItemType Directory -Force -Path (Split-Path $m20Ask) | Out-Null
  Set-Content -Path $m20Ask -Value "@echo '" -Encoding Ascii
}

Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "  火源识别控制台（双目红外采集 / 标定 / 3D测距与一键灭火）" -ForegroundColor Cyan
Write-Host "========================================================" -ForegroundColor Cyan

# [1/4] 确保 GOS (10.21.31.104) 对准桥接节点 m20_aim_bridge.py (:9110) 正在运行
Write-Host "[1/4] 检查 GOS 对准桥接服务 (m20_aim_bridge :9110)..." -ForegroundColor Yellow
$env:SSH_ASKPASS = $m20Ask
$env:SSH_ASKPASS_REQUIRE = "force"
$env:DISPLAY = "1"
$gosArgs = $null
if (Test-Connection -ComputerName "10.21.31.104" -Count 1 -Quiet) {
  $gosArgs = @("-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=4", "user@10.21.31.104")
} elseif (Test-Connection -ComputerName "192.168.110.84" -Count 1 -Quiet) {
  $gosArgs = @("-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=4", "-J", "user@192.168.110.84", "user@10.21.31.104")
}
if ($gosArgs) {
  $gRes = & ssh @gosArgs "bash /var/opt/robot/data/fyp_nav_ws/start_m20_aim_bridge.sh" 2>&1
  if (($gRes -join "`n") -match "GOS_AIM_OK") {
    Write-Host "      GOS 对准桥接 (:9110 -> /STEER) 已就绪！" -ForegroundColor Green
  } else {
    Write-Host "      [WARN] GOS 对准桥接未就绪（不影响采集/标定/测距）：$gRes" -ForegroundColor Yellow
  }
} else {
  Write-Host "      [WARN] 未检测到机器狗 GOS，一键灭火将暂不可用（采集/标定/测距正常）" -ForegroundColor Yellow
}

# [2/4] 自动检测 Orin（实验区 Wi-Fi 192.168.110.49 / 千兆有线 10.21.31.50）并拉起 :8095
$env:SSH_ASKPASS = $orinAsk
$env:SSH_ASKPASS_REQUIRE = "force"
$env:DISPLAY = "1"
$candidates = @(
  @{ Ip = "192.168.110.49"; Desc = "实验区 Wi-Fi (192.168.110.49)" },
  @{ Ip = "10.21.31.50";    Desc = "千兆有线内网 (10.21.31.50)" }
)
$sshOrin = @("-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=4")
$ensureOrin = 'bash ~/orin_detect_fire/start_web.sh'

$orinHost = $null
foreach ($c in $candidates) {
  if (-not (Test-Connection -ComputerName $c.Ip -Count 2 -Quiet)) { continue }
  Write-Host "[2/4] 连接 Orin ($($c.Desc)) 并确保 :8095 运行中..." -ForegroundColor Yellow
  $res = & ssh @sshOrin "orin1234@$($c.Ip)" $ensureOrin 2>&1
  if (($res -join "`n") -match "SSH_OK") {
    $orinHost = $c.Ip
    break
  }
}
if (-not $orinHost) {
  Write-Host "[ERROR] 未能连接 Orin (192.168.110.49 / 10.21.31.50)！" -ForegroundColor Red
  if (-not $NoBrowser) { Read-Host "按回车退出" }
  exit 1
}

$webReady = $false
for ($i = 0; $i -lt 10; $i++) {
  try {
    $wcWeb = New-Object System.Net.WebClient
    $wcWeb.Proxy = $null
    $st = $wcWeb.DownloadString("http://${orinHost}:8095/api/status")
    if ($st -match '"ok"\s*:\s*true') { $webReady = $true; break }
  } catch {}
  Start-Sleep -Milliseconds 600
}
if (-not $webReady) {
  Write-Host "[ERROR] Orin 网页服务 (http://${orinHost}:8095) 未响应！" -ForegroundColor Red
  if (-not $NoBrowser) { Read-Host "按回车退出" }
  exit 1
}
Write-Host "      Orin 火源识别控制台 (:8095) 已就绪！" -ForegroundColor Green

# [3/4] 确保本机 Windows 落盘代理 (:8096 -> D:\orin_detect_fire\) 在后台运行
Write-Host "[3/4] 检查本机数据落盘服务 (:8096 -> D:\orin_detect_fire)..." -ForegroundColor Yellow
$saverUp = $false
try {
  $wc = New-Object System.Net.WebClient
  $wc.Proxy = $null
  if ($wc.DownloadString("http://127.0.0.1:8096/health") -match '"ok"\s*:\s*true') { $saverUp = $true }
} catch {}
if (-not $saverUp) {
  $saverScript = Join-Path $root "win_dataset_saver.ps1"
  if (Test-Path $saverScript) {
    Start-Process -WindowStyle Hidden powershell -ArgumentList "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "`"$saverScript`""
    for ($i = 0; $i -lt 8; $i++) {
      Start-Sleep -Milliseconds 350
      try {
        $wc2 = New-Object System.Net.WebClient
        $wc2.Proxy = $null
        if ($wc2.DownloadString("http://127.0.0.1:8096/health") -match '"ok"\s*:\s*true') { $saverUp = $true; break }
      } catch {}
    }
  }
}
if ($saverUp) {
  Write-Host "      本机落盘服务 (:8096) 在线！" -ForegroundColor Green
} else {
  Write-Host "      [WARN] 本机落盘服务 (:8096) 未启动，采集数据将暂存于 Orin 本机" -ForegroundColor Yellow
}

# [4/4] 打开统一「火源识别控制台」网页
$url = "http://${orinHost}:8095"
Write-Host "[4/4] 正在打开火源识别控制台: $url" -ForegroundColor Green
if (-not $NoBrowser) {
  Start-Process $url
  Write-Host "[OK] 已打开网页！本窗口 3 秒后自动关闭。" -ForegroundColor Green
  Start-Sleep -Seconds 3
} else {
  Write-Host "[OK] 自检通过（-NoBrowser 模式）。" -ForegroundColor Green
}
