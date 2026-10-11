"""client.monitor — 弱PC 监测采集半区（03 计划 T3/T5/T6 client 侧）。"""

from .reporter import TelemetryClient
from .collectors import BacklogSampler, HostStats
from .backend_hooks import MonitoredBackend
from .probe_sender import ProbeConfig, ProbeSender

__all__ = ["TelemetryClient", "BacklogSampler", "HostStats", "MonitoredBackend",
           "ProbeConfig", "ProbeSender"]
