# E6.3 演示 checklist 与彩排表（三幕演示）

## 场地与拓扑

- 网线直连：server(强PC, 192.168.50.1) ↔ client(弱PC, 192.168.50.2)，千兆网口/网线，
  关网卡 EEE（节能以太网）；
- IP 表：

| 机 | 角色 | IP | 端口 |
|---|---|---|---|
| 强PC | server | 192.168.50.1 | 8000 控制台+healthz / 9000 数据面 / 9300 控制 / 9301 遥测 |
| 弱PC | client | 192.168.50.2 | 8800 客户端 UI（127.0.0.1 回环） |

- 直连若落"未识别网络"：`Set-NetConnectionProfile -InterfaceAlias <网卡> -NetworkCategory Private`；
- 防火墙：server 管理员跑 `scripts\firewall_rules.ps1`（幂等）。

## 开机序列（严格按序）

1. server 机：`scripts\start_server.ps1`（内含 check_env 门禁）→ healthz 200；
2. client 机：`scripts\start_client.ps1`（等 server 就绪提示）→ `http://127.0.0.1:8800` 可开；
3. 控制台：任一机浏览器 `http://192.168.50.1:8000/`；
4. 演示机（可选）：`python tools\hotkeys.py --control ws://192.168.50.1:9300` 热键待命。

## 三幕时间线（节拍卡）

| 幕 | 内容 | 触发 |
|---|---|---|
| 第一幕 | Part A 基线叙述（L3 全本地，300ms 预算表） | E2 素材/数据 |
| 第二幕 | 切分对比（manual_L3 / L0 / static_opt） | 控制台按钮或 F5–F7 |
| 第三幕 | 动态切换（弱网驱动自动降档/恢复） | F7（net_1m）→ 观察 placement.changed → F10 恢复 |
| 加映 | RTT 触发 | F9（net_lag200） |
| 00:20 | 限 6Mbps 精确值 | `inject.py --control ws://192.168.50.1:9300 --rate-mbps 6` |
| 01:30 | 近似断流 | F8（0.05Mbps） |
| 02:30 | 全部恢复 | F10 |

热键表：F1–F4 = FORCE_TIER L0–L3（ttl 300s）；F5/F6/F7 = 20/5/1 Mbps；F8 ≈断流；
F9 = 纯延迟 200ms；F10 = 清除注入；ESC×2(1s) 退出热键进程。

## 彩排记录表（10 次）

| # | 日期 | 第一幕 | 第二幕切分 | 第三幕切换 | 热键 | 兜底是否触发 | 备注 |
|---|---|---|---|---|---|---|---|
| 1 | | ✓/✗ | | | | | |
| 2 | | | | | | | |

## 兜底切换决策树

- 摄头/麦克风故障 → OBS 虚拟摄 + 预置 wav（`docs/demo/obs_setup.md`，
  `--skip-capture-check` 启动）；
- 决策器在线切换不理想 → 第三幕改半自动：手动 F1–F4 走档位；
- server 起不来 → 两机各自单机形态演示（L3），控制台演示改为截图讲述。

## 物品清单

- [ ] 千兆网线 ×2（1 主 1 备）、备用路由器（直连异常时降级交换）
- [ ] 两机电源、演示转接（HDMI）、翻页器
- [ ] OBS 预录视频（interview_a/b.mp4）与 9 个 wav 已在 client 机
- [ ] U 盘：wheels + models 离线介质（现场重装兜底）
- [ ] 本 checklist 打印件 + IP 表卡
