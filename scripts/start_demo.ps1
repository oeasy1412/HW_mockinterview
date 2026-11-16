# 一键启动演示（server + client），离线 env 防 HF 网络探挂
# 用法：powershell -ExecutionPolicy Bypass -File scripts\start_demo.ps1；停止：结束两个 python.exe
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path | Split-Path -Parent
$py = Join-Path $root ".venv\Scripts\python.exe"
Start-Process -FilePath $py -ArgumentList "-u","-m","server","--config","configs\server.toml" -WorkingDirectory $root -WindowStyle Hidden -RedirectStandardOutput (Join-Path $root "server_run.log") -RedirectStandardError (Join-Path $root "server_run.err")
Start-Sleep -Seconds 12
Start-Process -FilePath $py -ArgumentList "-u","-m","client","--config","configs\client_real.toml" -WorkingDirectory $root -WindowStyle Hidden -RedirectStandardOutput (Join-Path $root "client_real.log") -RedirectStandardError (Join-Path $root "client_real.err")
Write-Host "server(:9000/:9300/:9301/:10300) + client(:8800) 已启动；浏览器打开 http://127.0.0.1:10300/ 与 http://127.0.0.1:8800/"
