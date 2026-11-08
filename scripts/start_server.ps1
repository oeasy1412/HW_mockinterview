# start_server.ps1 —— 强PC server 启动（含 check_env 门禁）
# 启动顺序：server -> client -> 控制台；首次装机前置四步脚本全 PASS

param([string]$Repo = "D:\mockinterview")

chcp 65001 | Out-Null
$Py = "$Repo\.venv\Scripts\python.exe"   # 绝对路径，禁 py launcher（注册表已损坏）

$Config = "$Repo\configs\server.toml"   # 生产档配置
if (-not (Test-Path $Config)) {
  if (Test-Path "$Repo\configs\dev_server.toml") {
    $Config = "$Repo\configs\dev_server.toml"   # 单机回环开发档回退
    Write-Warning "configs\server.toml 不存在，回退开发档 dev_server.toml"
  } else {
    Write-Error "缺 $Repo\configs\server.toml（且无 dev_server.toml）——先落配置再启动"
    exit 2
  }
}

& $Py "$Repo\scripts\check_env.py" --role server
if ($LASTEXITCODE -ne 0) {
  Write-Error "check_env FAIL（exit $LASTEXITCODE）——阻断启动"
  exit $LASTEXITCODE
}

New-Item -ItemType Directory -Force "$Repo\logs" | Out-Null
$Log = "$Repo\logs\server_$(Get-Date -Format yyyyMMdd_HHmmss).log"
Write-Host "server 日志 → $Log"

& $Py -m server --config "$Config" 2>&1 |
  Tee-Object -FilePath $Log
