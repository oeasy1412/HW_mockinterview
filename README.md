# mockinterview — 流式 AI 模拟面试官

三支路（pose / asr / score）数据面 + 运行时动态切分控制面。单仓库双部署：server 与 client 角色由 `python -m` 入口 + config 决定，不打包分发。

## 锁定环境

- 仓库根 `D:\mockinterview`（ASCII；mediapipe C++ 层读不了中文路径）
- 解释器 `D:\Python311\python.exe`（py launcher 已损坏，一律绝对路径）
- venv `D:\mockinterview\.venv`（下文 `PY` 即 `.venv\Scripts\python.exe`）
- 端口：server `9000` 数据面（**唯一限速对象**）/ `9300` 控制 / `9301` 遥测 / `8300` 控制台+healthz；client `8800`（127.0.0.1 回环）。控制台不用 8000：本机 Windows 把 7933–8032 段列为保留端口，8000 绑不上

## 五分钟上手

```powershell
# 1) 建环境（联网机；离线机见下）
D:\Python311\python.exe -m venv D:\mockinterview\.venv
D:\mockinterview\.venv\Scripts\python.exe -m pip install --proxy http://127.0.0.1:7897 `
  -r requirements\dev.txt -r requirements\client.txt

# 2) 起服务端（:9000 数据面 / :8300 控制台）
D:\mockinterview\.venv\Scripts\python.exe -m server

# 3) 起客户端，浏览器打开 http://127.0.0.1:8800
D:\mockinterview\.venv\Scripts\python.exe -m client
```

离线两机部署（先在联网机 `scripts/make_wheels.ps1` 制好 `wheels/`，介质 ≥3GB）：

```powershell
D:\mockinterview\.venv\Scripts\python.exe -m pip install --no-index `
  --find-links=D:\mockinterview\wheels -r requirements\dev.txt -r requirements\client.txt
# 服务器角色换 -r requirements\server.txt
```

测试：`D:\mockinterview\.venv\Scripts\python.exe -m pytest`（契约层 ≈70 用例）。

## 目录速览

- `common/` — 六子包契约层（schema / backends / costmodel / ratelimit / codec / util）；零 IO 入口，禁止反向依赖 client/server
- `common/engines/` — pose/asr/score 引擎封装壳（双端复用）
- `client/` — 弱PC 端；`server/` — 强PC 端；`console/` — 控制台单页
- `models/` — 模型文件不入库；`models/manifest.json`（sha256 清单）入库
- `scripts/` — `make_wheels.ps1`（离线介质）/ `manifest.py`（模型清单）/ `seed_pose_models.py`（tflite 预置）

## Windows 坑位速查（全在 requirements 注释与 smoke 记录）

numpy 锁 1.26.4（mediapipe 0.10.21 与 numpy>=2 冲突）；仅 opencv-contrib-python（与 opencv-python 双装互删）；pip 缓存与 TMP 必须指 D 盘（C 盘仅 ~1GB）；PowerShell 先 `chcp 65001`。
