# mockinterview — 流式 AI 模拟面试官

本地局域网部署的模拟面试练习系统：你对着麦克风、摄像头答题，系统实时听（语音识别）、看（姿态估计）、评（内容表达），边答边反馈追问，答完按评分量表打分。

它针对的痛点是：像样的面试练习需要"真现场感"，但语音识别、姿态估计这些重推理全压在考生一台机器上吃不消。做法是把两台普通电脑网线直连——弱 PC 只管采集和考生界面，强 PC 跑重模型；运行中根据实时网络和负载，自动决定语音识别、姿态、评分这些计算在哪台机器上跑，网络变差时自动降低占用，保证不中断。全程不出局域网，不依赖任何云端。同一套代码，`python -m server` / `python -m client` 加一份 TOML 配置决定角色。

> 详细设计见 [docs/基础架构.md](docs/基础架构.md)，实施过程与决策记录见 [docs/开发与实施记录.md](docs/开发与实施记录.md)。

## 锁定环境
- 解释器 `python.exe`
- venv `.venv`（下文 `PY` 即 `.venv\Scripts\python.exe`）
- 端口：server `9000` 数据传输（**弱网实验只对这个端口限速**）/ `9300` 控制 / `9301` 运行状态 / 控制台 `10300`；client `8800`（127.0.0.1 回环）。

| 端口 | 干什么用的 |
|---|---|
| **:9000** | 传输面试的实时数据：麦克风声音、摄像头画面、识别结果。弱网实验只对这个端口限速，用来模拟网络变差 |
| **:9300** | 传输控制命令：通知考生端用哪个模型、在哪台机器上计算；同时用来确认服务器是否在线 |
| **:9301** | 传输运行状态：语音识别速度、画面帧率、网络延迟等数据，供控制台显示和自动决策使用 |
| **:10300** | 控制台网页：在浏览器里查看运行状态、手动指定运行档位、模拟弱网 |
| **:8800** | 考生答题网页：只在本机浏览器打开，不对局域网开放 |

拆成多个端口的原因：弱网实验需要"只给数据传输降速"；控制和状态数据走独立端口，网络被限速后系统仍能收到切换命令、看到运行状态。测网速的数据包则走 :9000，因为要测的就是这条被限速的线路。

## 如何部署
```powershell
# 1) 建环境（联网机；离线机见下）
python.exe -m venv .\.venv
.\.venv\Scripts\python.exe -m pip install -r requirements\dev.txt -r requirements\client.txt

# 2) 起服务端（:9000 数据面 / :9300 控制 / :9301 遥测 / :10300 控制台，见 server.toml）
.\.venv\Scripts\python.exe -m server --config configs/server.toml

# 3) 起客户端，浏览器打开 http://127.0.0.1:8800
.\.venv\Scripts\python.exe -m client --config configs/client_real.toml
```

第一次跑之前，先把模型权重补上（见下节），否则三支路起不来。

真双机部署时，把所用 client 配置里 `[link] url` 与 `[control]` 两个 URL 的 `127.0.0.1` 改成 server 的局域网 IP（如：组网约定 `192.168.50.1`）；本机单机体验则保持 127.0.0.1 直接可用。

离线两机部署（先在联网机 `scripts/make_wheels.ps1` 制好 `wheels/`，介质 ≥3GB）：
```powershell
.\.venv\Scripts\python.exe -m pip install --no-index --find-links=.\wheels -r requirements\dev.txt -r requirements\client.txt
# 服务器角色换 -r requirements\server.txt
```

测试：`.\.venv\Scripts\python.exe -m pytest`（契约层 ≈470 用例）。

## 补模型权重（克隆后必做）

权重不入库，`models/` 随仓库只有 `manifest.json`（sha256 清单）。缺权重时语音识别、姿态、评分三个功能都起不来，按手头条件三选一：

```powershell
# 联网机：直接从 HuggingFace 拉（与 docs/开发与实施记录.md §七 一致）
huggingface-cli download csukuangfj/sherpa-onnx-paraformer-zh-2023-09-14 --local-dir models/asr_paraformer
huggingface-cli download csukuangfj/sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23 --local-dir models/asr_zipformer14m
# 可选：sensevoice-small（client 备用小模型档，默认档用不到，可不下载）
huggingface-cli download csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17 --local-dir models/asr_sensevoice
huggingface-cli download convaiinnovations/laya-multilingual --local-dir models/laya_multilingual
.\.venv\Scripts\python.exe scripts\manifest.py models/ > models/manifest.json

# 离线机：有冒烟素材目录（要求 asr/models/paraformer、asr/models/zipformer、laya/models/laya 三个子目录）
.\.venv\Scripts\python.exe scripts\sync_models.py --src <素材根目录>

# 拿到完整离线介质（wheels/ ≥3GB）：装依赖→复核清单→seed pose→体检，一条龙
powershell -ExecutionPolicy Bypass -File scripts\install_offline.ps1
```

补完（以及以后换过权重）跑一次校验：`.\.venv\Scripts\python.exe scripts\sync_models.py --verify`，全部一致才算齐。

两个坑：
- pose 的三个 tflite 不在上面任何命令里——联网机首次起客户端时 mediapipe 自动下载；换离线机前记得把 `models/pose/` 整个拷走，否则 `--verify` 直接 FAIL（manifest 里记着 pose/ 下 4 个文件），装好后由 `seed_pose_models.py` 预置进 mediapipe（`install_offline.ps1` 已含这步）。
- 前两种方式都会重新生成 `models/manifest.json`，记得把它随权重一起提交，别人校验才有基准。

## 目录速览
| 目录 | 是什么 | 里面有什么 |
|---|---|---|
| `common/` | 双端共用契约层（零 IO，禁止反向依赖 client/server） | `schema/` 消息与切分数据结构（messages/placement/control/telemetry）、`backends/` 引擎后端契约（base/types/contract/stub）、`engines/` 三支路引擎封装壳（pose/asr/score_engine）、`costmodel/` 切分代价模型（solver + params.toml）、`ratelimit/` 令牌桶限速（bucket/gate/policy，只挂 :9000）、`codec/` 音频/关键点/JPEG 编解码、`telemetry/` 遥测事件、`util/` clock/logging/config |
| `client/` | 弱PC 端（`python -m client`，考生 UI :8800） | `app.py` 组合根；`capture/` 麦克风/摄像头/VAD 采集；`backends_local/` 三支路本地后端；`backends_remote/` 远程后端桩；`router/` 决策路由（`branch_router.py` 核心、`action_rules.py` `DEFAULT_CFG` 判定参数、句子分发/题库/追问/回合管理/姿态平滑/字幕锚定防回跳）；`control/` 控制平面客户端（decider/executor/monitor/rule_shell/events/control_link→:9300）；`data/` 数据面链路→:9000；`monitor/` 遥测采集上报→:9301；`ui/` 考生网页 |
| `server/` | 强PC 端（`python -m server`；数据面 :9000 / 控制 :9300 / 遥测 :9301 / 控制台 :10300） | `gateway.py` 数据面网关、`console_api.py` 控制台 API；`remote_host/` 远程执行宿主（asr/pose/score_host、引擎池 pools、session、gateway_dataplane、applier）；`controlplane/` 控制平面服务端（control_ws/probe/commands）；`telemetry_sink/` 遥测汇（hub/ws/jsonl/summary 落盘） |
| `console/` | 运营/调试控制台单页（:10300） | index.html + `js/`（app/state/ws/components）+ `css/` + `vendor/` 第三方库 |
| `configs/` | 全部 TOML 配置 | `server.toml`/`dev_server.toml` 服务端；`client_weak.toml`（弱PC）/`client_real.toml`（真机）/`client_loopback.toml`（本机回环）三种客户端档；`profiles/` 网络档位（net_1m/5m/20m/open/lag200）；`rubrics/` 评分量表（civil_v1.json） |
| `tests/` | pytest 契约层测试，目录镜像源码结构 | `common/`、`branches/`（pose/asr/score/dispatcher/anchor）、`router/`、`dataplane/`、`controlplane/`、`telemetry/`、`ui/`、`console/` + 根级 `test_assembly.py` 装配测试 |
| `scripts/` | 部署运维脚本 | `make_wheels.ps1` 离线介质、`install_offline.ps1` 离线装依赖、`check_env.py` 环境体检、`start_server/client/demo.ps1` 启动、`firewall_rules.ps1` 防火墙、`sync_models.py`/`manifest.py`/`seed_pose_models.py` 模型清单与预置 |
| `tools/` | 演示辅助 | `demo_server.py` 独立演示 server、`hotkeys.py` 快捷键 |
| `docs/` | 文档 | `基础架构.md`、`开发与实施记录.md`、`report/` 报告模板、`demo/` 演示 checklist 与 OBS 设置 |
| `models/` | 模型权重（不入库） | asr_sensevoice / asr_paraformer / asr_zipformer14m / pose / laya_multilingual；`manifest.json`（sha256 清单）入库 |
| `experiments/` | 实验产物（results 不入库） | `matrix/` 实验矩阵、`profiles/`、`results/`、`index.csv`、`assets/` |
| `requirements/` | 分角色依赖清单 | base / client / server / dev 四份 txt + 根级 `requirements.lock` |

- 数据流向：`capture/` 采音视频 → `data/` 推 :9000 → server `remote_host/` 运行模型 → 运行数据回 :9301 → client `control/` 结合 `costmodel/` 决定各模块在哪台机器上运行 → `router/` 产出面试动作 → `ui/` 呈现。
