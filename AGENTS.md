# AGENTS.md —— 本仓库的 Agent 工作约定

流式 AI 模拟面试官：弱PC(client)↔强PC(server) 运行时动态计算切分。单仓库双部署，`python -m server` / `python -m client` + configs 决定角色。

## 环境与命令

- 解释器一律绝对路径：`D:\mockinterview\.venv\Scripts\python.exe`（py launcher 已损坏）
- 测试：`.venv\Scripts\python.exe -m pytest -q`（全量 ≈65s；改动后必须跑通再交付）
- 启动顺序：server → client → 浏览器（控制台 :10300，考生 UI :8800）；重启 client 即可让代码生效
- 仓库必须在 ASCII 路径（mediapipe C++ 读不了中文路径）

## 注释规范（硬性，交老师前逐条自检）

1. **全中文**，每条注释只说清两件事之一：它在做什么 / 用了什么设计模式或体系结构。一两行足够。
2. 模块 docstring ≤2 行；类/函数 docstring ≤1 行（仅当不看实现猜不到时才写）；参数逐条说明删除。
3. 行内注释单行，只写"为什么"或不明显的"做什么"；复述代码的删。
4. **禁止内部编号**：B2-xx / D1~D10 / T8 / P0-x / F1 / wave2 / "详见 xx 计划"等一律不得出现在注释里。老师看不懂，也没必要存在。
5. 值得保留的语义（压缩成短句，不丢）：设计模式点名（策略/状态机/组合根/外观/发布订阅/生产者-消费者）、硬不变量（epoch 单调、音频无损禁丢、限速只挂 :9000、安全阀不经决策器、字幕锚定防回跳）、踩坑警告（一行）。
6. 改代码必须同步改相关注释——注释与实现不符比没有注释更糟。
7. 例外：LICENSE 头、console/vendor/ 第三方库、字符串字面量（argparse help 等）不动。

## 其他硬规则

- 只动注释时不得顺手动代码/键值；configs/*.toml 改后用 tomllib 验证，.py 用 py_compile 验证。
- models/、wheels/、.venv/、logs/、experiments/results/ 不入库不入注释范围。
- 关键判定参数集中在 `client/router/action_rules.py` 的 `DEFAULT_CFG` 与 `configs/*.toml`，不要散落硬编码。
- 分层纪律：common/ 禁止反向依赖 client/server；client/server 互不 import。
