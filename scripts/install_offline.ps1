# E5.5 install_offline.ps1 —— 离线 wheels 装机（两机；断网机禁 Wi-Fi 后完整跑通）
# 装机 runbook 序列：install_offline -> sync_models -> seed_pose_models -> check_env
# 前置：wheels\ 目录由开发机 make_wheels.ps1 制作（介质预留 >=3GB，torch CPU 轮子大）

param(
  [string]$Repo = "D:\mockinterview",
  [string]$Python = "D:\Python311\python.exe",
  [string]$WheelsDir = ""
)
if (-not $WheelsDir) { $WheelsDir = "$Repo\wheels" }

$ErrorActionPreference = "Stop"
if (-not (Test-Path $Python)) {
  Write-Error "解释器不存在: $Python（py launcher 禁用，必须 D:\Python311\python.exe）"
  exit 2
}
if (-not (Test-Path $WheelsDir)) {
  Write-Error "wheels 目录不存在: $WheelsDir（先在开发机跑 scripts\make_wheels.ps1 并拷贝）"
  exit 2
}
if (-not (Test-Path "$Repo\.venv")) {
  Write-Host "创建 venv: $Python -m venv $Repo\.venv"
  & $Python -m venv "$Repo\.venv"
}

$Py = "$Repo\.venv\Scripts\python.exe"
$env:PIP_CACHE_DIR = "$Repo\.pipcache"
$env:TMP = "$Repo\.tmp"
$env:TEMP = "$Repo\.tmp"
New-Item -ItemType Directory -Force "$Repo\.pipcache", "$Repo\.tmp" | Out-Null

Write-Host "== 离线安装（--no-index --find-links）=="
& $Py -m pip install --no-index --find-links="$WheelsDir" -r "$Repo\requirements\base.txt"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $Py -m pip install --no-index --find-links="$WheelsDir" -r "$Repo\requirements\client.txt"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $Py -m pip install --no-index --find-links="$WheelsDir" -r "$Repo\requirements\server.txt"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $Py -m pip install --no-index --find-links="$WheelsDir" pytest pytest-asyncio
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "== freeze → requirements.lock =="
& $Py -m pip freeze | Out-File -Encoding utf8 "$Repo\requirements\requirements.lock"

Write-Host "== 模型同步 + tflite 预置（models\ 已随介质拷入则 sync --verify 即可）=="
if (Test-Path "$Repo\models\manifest.json") {
  & $Py "$Repo\scripts\sync_models.py" --verify
  if ($LASTEXITCODE -ne 0) { Write-Warning "manifest 复核不符——用 sync_models.py --src <smoke> 重同步" }
}
& $Py "$Repo\scripts\seed_pose_models.py"

Write-Host "== 终检：check_env（第 1/2/3 项必须 PASS）=="
& $Py "$Repo\scripts\check_env.py" --role both
exit $LASTEXITCODE
