"""client.monitor — 弱PC 监测采集半区（遥测上报/积压采样/主机统计/探测发送/后端钩子）。"""

from .reporter import TelemetryClient
from .collectors import BacklogSampler, HostStats
from .backend_hooks import MonitoredBackend
from .probe_sender import ProbeConfig, ProbeSender

__all__ = ["TelemetryClient", "BacklogSampler", "HostStats", "MonitoredBackend",
           "ProbeConfig", "ProbeSender"]
