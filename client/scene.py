"""client/scene.py —— MOCKINTERV_SCENE 场景注入：场景 TOML 覆盖项 → 客户端配置合并。

场景 toml 字段 → 配置覆盖（唯一注入通道，runner 与 client 两侧共用同一口径）：
- video_source："camera"=真实摄像头(0)；"null"=person.jpg 循环器；路径=视频文件源（capture 支持）
- audio_source：wav 路径列表 → mic.device="null" + mic.audio_source 播放列表（capture 支持）
- [placement] 段：整体覆盖初始 placement（不 deep_merge，避免与基线档位残留拼接）
- pose_tier：c0/c1/c2 → placement.assignments.pose = {side:"client", tier:...}（pose 归 client=基线 L3 全本地形态）
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from common.util.config import deep_merge, load_toml, resolve_repo_path

SCENE_ENV = "MOCKINTERV_SCENE"
SCENE_NAME_ENV = "MOCKINTERV_SCENE_NAME"


def scene_overrides(scene: dict[str, Any]) -> dict[str, Any]:
    """场景 toml → 配置覆盖树（供 deep_merge；placement 除外，见 apply_scene）。"""
    video = str(scene.get("video_source", "null"))
    if video == "camera":
        camera: dict[str, Any] = {"device": 0}
    elif video == "null":
        camera = {"device": "null"}
    else:
        camera = {"device": str(resolve_repo_path(video))}  # 视频文件源路径
    audio = scene.get("audio_source") or []
    mic: dict[str, Any] = {"device": "null"}
    if audio:
        mic["audio_source"] = [str(resolve_repo_path(p)) for p in audio]
    return {"camera": camera, "mic": mic}


def load_scene(scene_path: Path) -> dict[str, Any]:
    """场景 TOML → dict；缺必需键即报错（与 run_baseline.load_scene 同口径）。"""
    data = load_toml(scene_path)
    for key in ("name", "duration_s", "video_source", "audio_source", "pose_tier"):
        if key not in data:
            raise SystemExit(f"ERROR: 场景 {scene_path} 缺键 {key}")
    return data


def apply_scene(raw: dict[str, Any], scene: dict[str, Any]) -> dict[str, Any]:
    """场景覆盖合入客户端原始配置树：[camera]/[mic] deep_merge；[placement] 整体覆盖；
    pose_tier 映射为全本地 pose 档（基线要求 L3 全本地形态）。"""
    raw = deep_merge(raw, scene_overrides(scene))
    if isinstance(scene.get("placement"), dict):
        raw["placement"] = dict(scene["placement"])  # 整体覆盖，不与基线拼接
    pose_tier = scene.get("pose_tier")
    if pose_tier:
        placement = dict(raw.get("placement", {}))
        assignments = dict(placement.get("assignments", {}))
        assignments["pose"] = {"side": "client", "tier": str(pose_tier)}
        placement["assignments"] = assignments
        raw["placement"] = placement
    return raw


def apply_scene_env(raw: dict[str, Any], environ: dict[str, str] | None = None) -> dict[str, Any]:
    """load_client_config 钩子：MOCKINTERV_SCENE 指向场景 toml 时合入覆盖；未设置则原样返回。"""
    env = os.environ if environ is None else environ
    scene_path = env.get(SCENE_ENV)
    if not scene_path:
        return raw
    return apply_scene(raw, load_scene(resolve_repo_path(scene_path)))
