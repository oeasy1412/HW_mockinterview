"""common — 双端共享契约层。

零 IO 入口（无 __main__、不起服务、不读全局配置）；禁止反向依赖 client/server。
子包：schema / backends / costmodel / ratelimit / codec / util；engines 为 wave2 引擎壳。
"""

__version__ = "0.1.0"
