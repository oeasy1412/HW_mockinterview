"""本地 ASR 后端：AsrEngine 的 client 侧装配（tier → models 目录解析）。

server 侧（asr_host）直接用 common/engines 的 AsrEngine；client 侧经本类
锚定仓库内模型目录，BranchRouter 以 ASRBackend Protocol 同签名 interchangeable。
单线程使用（口径同 AsrEngine）：只在 BranchRouter 音频线程内调用。
"""

from __future__ import annotations

from common.engines.asr_engine import AsrEngine
from common.util.config import resolve_repo_path

#: asr tier → 仓库内模型目录（models/asr_*，DP-0 布局）。
#: 部署配置，非协议真相：合法档位串目录单点 = common.schema.placement.ASR_TIER。
TIER_MODELS_DIR: dict[str, str] = {
    "paraformer-large-int8": "models/asr_paraformer",
    "zipformer-zh-14M-int8": "models/asr_zipformer14m",
}


class LocalASRBackend(AsrEngine):
    """本地推理后端：继承即实现 ASRBackend Protocol（每句一流，单线程）。"""

    def __init__(self, tier: str, num_threads: int | None = None) -> None:
        if tier not in TIER_MODELS_DIR:
            raise ValueError(f"unknown asr tier: {tier!r}, expected one of {sorted(TIER_MODELS_DIR)}")
        super().__init__(tier, resolve_repo_path(TIER_MODELS_DIR[tier]), num_threads)
