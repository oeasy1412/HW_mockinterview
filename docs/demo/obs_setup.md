# E6.2 OBS 虚拟摄像头兜底配置（演示第二/三幕摄头故障时的画面/音频替代）

## 画面兜底（OBS Studio）

1. OBS 添加「媒体源」→ 本地文件 `experiments/assets/video/interview_a.mp4` → 勾选「循环」；
2. 右下角「启动虚拟摄像机」（工具 → 可选：虚拟摄像机输出分辨率设 640×480，
   与采集层统一 resize 口径一致；OBS 默认输出分辨率可能不同）；
3. client 配置切 `configs/client_demo_video.toml`（`video_source = "obs"`，
   cv2 打开 "OBS Virtual Camera" 设备名）。走 EXT-3 同一 capture 钩子，与真人模式零代码分叉。

## 音频兜底（免虚拟声卡，规避 VB-Cable 安装风险）

`audio_source = "assets/audio/q1_normal.wav"` 文件流直供（E2.1 录制的 16kHz mono wav）。

## 彩排判定

- 摄像头拔除 + 麦克风禁用后，`check_env --role client` 第 7 项 FAIL →
  兜底配置启动时加 `--skip-capture-check`（仅演示配置生效），其余七项照常；
- 验收：`python -m client --config configs\client_demo_video.toml` 正常出骨架与字幕，
  姿态 fps 与真人模式同量级。

## client_demo_video.toml 要点（与 client_weak.toml 的差异仅三处）

```toml
[client.capture]        # 配置节名以模块计划 client 配置 schema 为准
video_source = "obs"    # camera | obs | 视频路径
audio_source = "assets/audio/q1_normal.wav"
skip_capture_check = true
```

（该配置文件属模块计划 client 配置 schema 交付面；本文件先钉差异键口径。）
