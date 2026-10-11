# 开发机执行（需外网+Clash）。产物 wheels/ ≈2.5-3GB（torch 大轮子），介质预留 ≥3GB。
$ErrorActionPreference = "Stop"
chcp 65001
$env:PIP_CACHE_DIR = "D:\mockinterview\.pipcache"     # C 盘仅 ~1GB，必指 D 盘（smoke 坑#3）
$env:TMP = "D:\mockinterview\.tmp"; $env:TEMP = "D:\mockinterview\.tmp"
$env:HTTP_PROXY = "http://127.0.0.1:7897"; $env:HTTPS_PROXY = "http://127.0.0.1:7897"
D:\Python311\python.exe -m pip download --proxy http://127.0.0.1:7897 `
  -r requirements\dev.txt -r requirements\client.txt -r requirements\server.txt `
  -d wheels\ --only-binary=:all:
Write-Host "wheels/ 完成：$((Get-ChildItem wheels\*.whl).Count) 个 wheel"
