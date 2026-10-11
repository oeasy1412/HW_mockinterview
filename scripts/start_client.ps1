# E5.3 start_client.ps1 —— 弱PC client 启动（含 check_env 门禁 + server 就绪探测）
# 启动顺序纪律：server -> client -> 控制台 http://192.168.50.1:8000/
# 演示兜底（摄头/麦克风不可用时）：python -m client --config configs\client_demo_video.toml --skip-capture-check

param(
  [string]$Repo = "D:\mockinterview",
  [string]$ServerHealth = "http://192.168.50.1:8000/healthz"
)

chcp 65001 | Out-Null
$Py = "$Repo\.venv\Scripts\python.exe"   # 绝对路径，禁 py launcher

if (-not (Test-Path "$Repo\configs\client_weak.toml")) {
  Write-Error "缺 $Repo\configs\client_weak.toml（client 配置，模块计划交付物）——先落配置再启动"
  exit 2
}

& $Py "$Repo\scripts\check_env.py" --role client
if ($LASTEXITCODE -ne 0) {
  Write-Error "check_env FAIL（exit $LASTEXITCODE）——阻断启动"
  exit $LASTEXITCODE
}

# server 就绪探测：30 次 ×1s，不阻塞但提示"server 未就绪"
$Ready = $false
for ($i = 0; $i -lt 30; $i++) {
  try {
    $r = Invoke-WebRequest -Uri $ServerHealth -UseBasicParsing -TimeoutSec 1
    if ($r.StatusCode -eq 200) { $Ready = $true; break }
  } catch { Start-Sleep -Seconds 1 }
}
if (-not $Ready) {
  Write-Warning "server 未就绪（$ServerHealth 30s 不通）——继续启动，但控制面/遥测将不可用直至 server 上线"
}

New-Item -ItemType Directory -Force "$Repo\logs" | Out-Null
$Log = "$Repo\logs\client_$(Get-Date -Format yyyyMMdd_HHmmss).log"
Write-Host "client 日志 → $Log；UI: http://127.0.0.1:8800"

& $Py -m client --config "$Repo\configs\client_weak.toml" 2>&1 |
  Tee-Object -FilePath $Log
