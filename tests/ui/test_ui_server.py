"""UIServer 构造契约：显式 static_dir 接受 str/Path；host 断言拒绝非回环绑定。"""

from client.ui.server import UiEventBus, UIServer


def test_explicit_static_dir_str_and_path(tmp_path) -> None:
    """str 与 Path 等价生效（回归：曾缺 Path 导入致 NameError）。"""
    assert UIServer(UiEventBus(), static_dir=str(tmp_path)).static_dir == tmp_path
    assert UIServer(UiEventBus(), static_dir=tmp_path).static_dir == tmp_path
