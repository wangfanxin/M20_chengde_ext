<#
.SYNOPSIS
  Windows 本机双目热成像数据集接收服务 (http://127.0.0.1:8096)
  将 Orin (:8095) 采集到的双目同步原图 + 640x512 float32 温度矩阵自动落盘到本机指定路径
  默认目录：D:\orin_detect_fire\dataset
#>
param(
  [string]$DefaultSaveDir = "D:\orin_detect_fire\dataset",
  [int]$Port = 8096
)

Add-Type -AssemblyName System.IO.Compression.FileSystem
$ErrorActionPreference = "Stop"

$script:SaveDir = $DefaultSaveDir
if (-not (Test-Path $script:SaveDir)) {
  New-Item -ItemType Directory -Force -Path $script:SaveDir | Out-Null
}

function Get-DatasetStats([string]$Root) {
  $idxCsv = Join-Path $Root "index.csv"
  $byDist = @{}
  $recent = New-Object System.Collections.ArrayList
  $total = 0
  if (Test-Path $idxCsv) {
    try {
      $rows = @(Import-Csv -Path $idxCsv -Encoding UTF8)
      $total = $rows.Count
      foreach ($r in $rows) {
        $dval = 0.0
        [void][double]::TryParse($r.distance_m, [ref]$dval)
        $dk = ("{0:F2}m" -f $dval)
        if ($byDist.ContainsKey($dk)) { $byDist[$dk]++ } else { $byDist[$dk] = 1 }
      }
      $slice = if ($rows.Count -gt 12) { $rows[($rows.Count - 12)..($rows.Count - 1)] } else { $rows }
      [Array]::Reverse($slice)
      foreach ($r in $slice) {
        [void]$recent.Add(@{
          frame_id = $r.frame_id
          distance_m = $r.distance_m
          has_fire = $r.has_fire
          scene_tag = $r.scene_tag
          cam1_max_c = $r.cam1_max_c
          cam2_max_c = $r.cam2_max_c
          disparity_u = $r.disparity_u
          sync_skew_ms = $r.sync_skew_ms
          rel_dir = $r.rel_dir
        })
      }
    } catch {}
  }
  $orderedDist = [ordered]@{}
  $byDist.Keys | Sort-Object { [double]($_ -replace 'm$','') } | ForEach-Object { $orderedDist[$_] = $byDist[$_] }
  return @{
    save_dir = $Root
    total = $total
    by_distance = $orderedDist
    recent = $recent
  }
}

function Send-Json($Resp, $Obj, [int]$Code = 200) {
  $Resp.StatusCode = $Code
  $Resp.Headers["Access-Control-Allow-Origin"] = "*"
  $Resp.Headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
  $Resp.Headers["Access-Control-Allow-Headers"] = "Content-Type"
  $Resp.Headers["Access-Control-Allow-Private-Network"] = "true"
  $Resp.Headers["Cache-Control"] = "no-store"
  $Resp.ContentType = "application/json; charset=utf-8"
  $json = ($Obj | ConvertTo-Json -Depth 8 -Compress)
  $bytes = [System.Text.Encoding]::UTF8.GetBytes($json)
  $Resp.ContentLength64 = $bytes.Length
  $Resp.OutputStream.Write($bytes, 0, $bytes.Length)
  $Resp.OutputStream.Close()
}

$listener = New-Object System.Net.HttpListener
$listener.Prefixes.Add("http://127.0.0.1:$Port/")
$listener.Start()
Write-Host "[WinSaver] Listening on http://127.0.0.1:$Port/ | DefaultSaveDir=$($script:SaveDir)" -ForegroundColor Green

$csvHeader = "frame_id,timestamp,distance_m,has_fire,scene_tag,cam1_max_c,cam1_max_u,cam1_max_v,cam2_max_c,cam2_max_u,cam2_max_v,disparity_u,sync_skew_ms,rel_dir"
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)

try {
  while ($listener.IsListening) {
    $ctx = $listener.GetContext()
    $req = $ctx.Request
    $resp = $ctx.Response
    try {
      if ($req.HttpMethod -eq "OPTIONS") {
        $resp.StatusCode = 204
        $resp.Headers["Access-Control-Allow-Origin"] = "*"
        $resp.Headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        $resp.Headers["Access-Control-Allow-Headers"] = "Content-Type"
        $resp.Headers["Access-Control-Allow-Private-Network"] = "true"
        $resp.Close()
        continue
      }

      $path = $req.Url.AbsolutePath
      if ($req.HttpMethod -eq "GET" -and $path -eq "/health") {
        Send-Json $resp @{ ok = $true; save_dir = $script:SaveDir; dataset_stats = (Get-DatasetStats $script:SaveDir) }
        continue
      }

      $reader = New-Object System.IO.StreamReader($req.InputStream, [System.Text.Encoding]::UTF8)
      $rawBody = $reader.ReadToEnd()
      $body = if ($rawBody) { $rawBody | ConvertFrom-Json } else { $null }

      if ($req.HttpMethod -eq "POST" -and $path -eq "/set_dir") {
        $nd = ($body.save_dir).Trim()
        if (-not $nd) { Send-Json $resp @{ ok = $false; error = "路径不能为空" } 400; continue }
        New-Item -ItemType Directory -Force -Path $nd | Out-Null
        $script:SaveDir = (Resolve-Path $nd).Path
        Send-Json $resp @{ ok = $true; save_dir = $script:SaveDir; dataset_stats = (Get-DatasetStats $script:SaveDir) }
        continue
      }

      if ($req.HttpMethod -eq "POST" -and $path -eq "/save") {
        $zipUrl = [string]$body.orin_zip_url
        $relDir = ([string]$body.rel_dir) -replace '/', '\'
        $winDir = if ($body.save_dir) { ([string]$body.save_dir).Trim() } else { $script:SaveDir }
        if ($winDir) {
          New-Item -ItemType Directory -Force -Path $winDir | Out-Null
          $script:SaveDir = (Resolve-Path $winDir).Path
        }
        $targetDir = Join-Path $script:SaveDir $relDir
        New-Item -ItemType Directory -Force -Path $targetDir | Out-Null

        $tmpZip = Join-Path $env:TEMP ("m20_cap_" + [guid]::NewGuid().ToString("N") + ".zip")
        try {
          $wc = New-Object System.Net.WebClient
          $wc.Proxy = $null
          $wc.DownloadFile($zipUrl, $tmpZip)
          [System.IO.Compression.ZipFile]::ExtractToDirectory($tmpZip, $targetDir)
        } finally {
          if (Test-Path $tmpZip) { Remove-Item -Force $tmpZip -ErrorAction SilentlyContinue }
        }

        # Append row to local index.csv
        $idxCsv = Join-Path $script:SaveDir "index.csv"
        if (-not (Test-Path $idxCsv) -or (Get-Item $idxCsv).Length -eq 0) {
          [System.IO.File]::WriteAllText($idxCsv, $csvHeader + "`r`n", $utf8NoBom)
        }
        $r = $body.csv_row
        $esc = { param($v) '"' + (([string]$v) -replace '"', '""') + '"' }
        $line = (@(
          (& $esc $r.frame_id), (& $esc $r.timestamp), (& $esc $r.distance_m), (& $esc $r.has_fire),
          (& $esc $r.scene_tag), (& $esc $r.cam1_max_c), (& $esc $r.cam1_max_u), (& $esc $r.cam1_max_v),
          (& $esc $r.cam2_max_c), (& $esc $r.cam2_max_u), (& $esc $r.cam2_max_v), (& $esc $r.disparity_u),
          (& $esc $r.sync_skew_ms), (& $esc ($relDir -replace '\\', '/'))
        ) -join ",") + "`r`n"
        [System.IO.File]::AppendAllText($idxCsv, $line, $utf8NoBom)

        Send-Json $resp @{
          ok = $true
          local_path = $targetDir
          save_dir = $script:SaveDir
          dataset_stats = (Get-DatasetStats $script:SaveDir)
        }
        continue
      }

      if ($req.HttpMethod -eq "POST" -and $path -eq "/save_zip") {
        $zipUrl = [string]$body.orin_zip_url
        $targetDir = ([string]$body.target_dir).Trim()
        if (-not $targetDir) { Send-Json $resp @{ ok = $false; error = "target_dir 不能为空" } 400; continue }
        New-Item -ItemType Directory -Force -Path $targetDir | Out-Null
        $tmpZip = Join-Path $env:TEMP ("m20_gen_" + [guid]::NewGuid().ToString("N") + ".zip")
        try {
          $wc = New-Object System.Net.WebClient
          $wc.Proxy = $null
          $wc.DownloadFile($zipUrl, $tmpZip)
          # Extract with overwrite support
          $archive = [System.IO.Compression.ZipFile]::OpenRead($tmpZip)
          try {
            foreach ($entry in $archive.Entries) {
              if (-not $entry.Name) { continue }
              $dest = Join-Path $targetDir ($entry.FullName -replace '/', '\')
              $destParent = Split-Path -Parent $dest
              if (-not (Test-Path $destParent)) { New-Item -ItemType Directory -Force -Path $destParent | Out-Null }
              [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $dest, $true)
            }
          } finally {
            $archive.Dispose()
          }
        } finally {
          if (Test-Path $tmpZip) { Remove-Item -Force $tmpZip -ErrorAction SilentlyContinue }
        }
        Send-Json $resp @{ ok = $true; local_path = (Resolve-Path $targetDir).Path }
        continue
      }

      if ($req.HttpMethod -eq "POST" -and $path -eq "/undo") {
        $idxCsv = Join-Path $script:SaveDir "index.csv"
        if (-not (Test-Path $idxCsv)) {
          Send-Json $resp @{ ok = $false; error = "本机目录没有可撤销的记录" }
          continue
        }
        $rows = @(Import-Csv -Path $idxCsv -Encoding UTF8)
        if ($rows.Count -eq 0) {
          Send-Json $resp @{ ok = $false; error = "本机目录记录为空" }
          continue
        }
        $last = $rows[$rows.Count - 1]
        $rel = ($last.rel_dir) -replace '/', '\'
        $target = Join-Path $script:SaveDir $rel
        if ($rel -and (Test-Path $target)) {
          Remove-Item -Recurse -Force $target -ErrorAction SilentlyContinue
        }
        $remain = if ($rows.Count -gt 1) { $rows[0..($rows.Count - 2)] } else { @() }
        if ($remain.Count -gt 0) {
          $remain | Export-Csv -Path $idxCsv -NoTypeInformation -Encoding UTF8
        } else {
          [System.IO.File]::WriteAllText($idxCsv, $csvHeader + "`r`n", $utf8NoBom)
        }
        Send-Json $resp @{ ok = $true; removed = $last.frame_id; dataset_stats = (Get-DatasetStats $script:SaveDir) }
        continue
      }

      Send-Json $resp @{ ok = $false; error = "Not found: $path" } 404
    } catch {
      try { Send-Json $resp @{ ok = $false; error = $_.Exception.Message } 500 } catch {}
    }
  }
} finally {
  $listener.Stop()
}
