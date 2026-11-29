"""profiler 打点助手单测：启用时发射走注入缝并附 scene 字段；未启用零开销直通。"""

from __future__ import annotations

import pytest

from client.monitor import profiler


@pytest.fixture()
def fresh_prof(monkeypatch):
    """重建进程级单例：环境变量在 import 时读取，须重载模块让 fixture 生效。"""
    import importlib
    importlib.reload(profiler)
    yield profiler.prof
    importlib.reload(profiler)  # 还原默认（未启用）状态，避免污染其他测试


def test_disabled_noop(fresh_prof, monkeypatch):
    """未启用：emit 直通不构造 dict、now_ms 恒 0（零开销口径）。"""
    assert not fresh_prof.enabled
    assert fresh_prof.now_ms() == 0.0
    fresh_prof.emit("fault.pose_e2e_ms", 12.5)  # 不应抛错、不产生任何输出


def test_enabled_emits_scene_and_value(fresh_prof, monkeypatch):
    """启用：注入假 emit 收集器，断言 kind 与 {"v", "scene"} 信封。"""
    monkeypatch.setenv("MOCKINTERV_PROFILE", "1")
    monkeypatch.setenv("MOCKINTERV_SCENE_NAME", "cam_slow")
    import importlib
    importlib.reload(profiler)
    p = profiler.prof
    assert p.enabled and p.scene == "cam_slow"
    seen: list[tuple[str, dict]] = []
    p.setup(lambda kind, value: seen.append((kind, value)))
    assert p.now_ms() > 0.0
    p.emit("fault.asr_first_partial_ms", 123.456)
    kind, value = seen[0]
    assert kind == "fault.asr_first_partial_ms"
    assert value["v"] == pytest.approx(123.456)
    assert value["scene"] == "cam_slow"


def test_enabled_without_setup_drops(fresh_prof, monkeypatch):
    """启用但未装配发射器（app 未起）：emit 静默丢弃不抛错。"""
    monkeypatch.setenv("MOCKINTERV_PROFILE", "1")
    import importlib
    importlib.reload(profiler)
    profiler.prof.emit("fault.ui_render_ms", 3.0)  # 无 emitter，不抛错
