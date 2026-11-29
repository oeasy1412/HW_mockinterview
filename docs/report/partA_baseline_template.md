# 单机基线报告模板（L3 全本地形态：方法论与结果格式）

## 1. 实验目的

在弱 PC 单机全本地形态（L3）下，测得三支路各处理段与端到端反馈时延的 P50/P90/P99 分布，
验证"端到端反馈 ≤300ms"预算可行性，同时产出真实管线工况下的 L_i 值（与微基准互校）。

## 2. 环境

| 项 | 值 |
|---|---|
| 弱 PC 型号/CPU/内存/OS | （config_snapshot.toml 环境声明段抄录） |
| Python / 依赖版本 / git rev | （同上） |
| 摄头/麦克风型号 | （同上） |
| 画面源 | 真人摄像头 / 预录视频A / 预录视频B |
| 语速组 | 慢 ≈3 字/s / 正常 ≈5 字/s / 快 ≈7 字/s（节拍器辅助） |

## 3. 方法

- **自变量**：画面源（真人 / 预录视频A / 预录视频B）× 语速（3 档）× 题目（governance 三题按序）。
  3×3=9 场景，每场景 120s 会话覆盖三题；姿态档加跑 c1 一轮作对照（默认 c0=L3 形态）。
- **因变量口径（300ms 预算支路分解）**：
  | 支路 | 端到端口径 | 组成段 | 单位 |
  |---|---|---|---|
  | 姿态 | 帧捕获 → 关键点就绪（含渲染上屏） | `pose.infer_ms + pose.pack_us/1000 + ui.render_ms` | 帧 |
  | 语音 | 句首音频 → 首个 partial 上屏 | `asr.first_partial_ms + ui.render_ms` | 句 |
  | 评分 | VAD 句尾 → 评分结果上屏 | `score.infer_ms + ui.render_ms` | 句 |
- **跑法**：`run_baseline.py --scene <场景.toml> --duration 120 --out experiments/results`，
  `MOCKINTERV_PROFILE=1` 打点；基线跑 L3 形态（PCM 直连无 Opus 传输），
  Opus 编码以影子方式并行执行（编码不发送）补测管线工况 `asr.opus_encode_ms`。
- **数据追溯**：`experiments/index.csv → <run_id>/summary.csv → telemetry.jsonl`。

## 4. 结果格式

`summary.csv`（run_baseline 自动产出）渲染为三线表：

| branch | segment | scene | unit | n | mean_ms | jitter_ms | p50_ms | p90_ms | p99_ms | budget_300_pass | pose_fps_mean | asr_rtf_mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pose | full | cam_slow | frame | | | | | | | ✓/✗ | | — |
| asr | first_partial | cam_slow | sentence | | | | | | | ✓/✗ | — | |
| score | e2e | cam_slow | sentence | | | | | | | ✓/✗ | — | — |

- **mean_ms**：同段延迟样本均值（与 P50/P90/P99 并列汇报，满足任务书"均值与 P50/P90/P99"要求）；
- **jitter_ms**：同段延迟的样本标准差，作为系统抖动（Jitter）度量口径
  （非网络 RFC3550 意义的到达间隔抖动）；jitter 越大说明该支路时延稳定性越差；
- **pose_fps_mean / asr_rtf_mean**：吞吐量列，取遥测 kind `pose.fps` / `asr.rtf`
  的样本均值，仅填在对应支路行（"—" 表示不适用）；遥测缺失时留空。
- **吞吐量验收线建议**：姿态 fps≥15、ASR RTF≤0.5、评分句耗时≤500ms
  （三支路吞吐量/延迟须满足实时交互要求；如与其他 docs 已定指标冲突，以 docs 为准）。

（9 场景 × 3 支路端到端行全列；附分段堆叠条形图：summarize/绘图函数复用，
matplotlib 出图，每支路一段，横轴 ms，标注 300ms 预算线。）

## 5. 预算核查

- 判定：三支路全部 `budget_300_pass=✓` ⇔ "端到端反馈 ≤300ms" 成立；
- 任一 ✗：列超预算支路的 p99 与 300ms 差值，归因到组成段最大贡献者
  （对照微基准 L_i：偏差 >20% 记管线开销，写入差异分析）；
- 与微基准互校表：`L_i(管线工况) vs L_i(微基准)`，偏差 >20% 需解释。
