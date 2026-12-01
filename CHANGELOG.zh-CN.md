# 版本记录

[English](CHANGELOG.md) · [简体中文](CHANGELOG.zh-CN.md)

版本号就是固件自己报的那个：启动横幅里的 `app x.y.z`、`GET /health` 里的 `app_version`、以及 `GET /v1/models`。数字写在 `VERSION` 文件里，标签是 `vx.y.z`。

## 0.2.1 - 2026-12-01

页面补上了连续用下去需要的东西：一个重新开始的按钮、一根显示这段对话占了多少上下文的条，还有以 Token/s 为单位的速度。

- `GET /` 上多了 **New conversation** 按钮。它把上面那些轮次从要发送的内容里去掉，并把面板复位；端口仍然记着自己解码过的 Token，所以新问题如果和之前某一轮相同，还是能接着算。
- `GET /v1/models` 现在会报 `context: {"positions": 256, "prefix_positions": 105}`——客户端要判断一段对话还剩多少空间，需要的就是这两个数。页面把它画成一根条，把工具前缀和这个端口为你解码过的部分分开显示：照着页面建议的两句问下去，会读到 `233 of 256 positions`、还剩 `23`。
- 每条回答在毫秒旁边也给出 Token/s：`prefill 1909 ms (40.9 tok/s, incl. reused) · decode 6875 ms (7.3 tok/s) · 50 tokens · first token 2509 ms · confidence 0.8709 · 60 prompt tokens reused, not decoded again`。输入处理的速度高于硬件本身约 10 Token/s 时会被标成 `incl. reused`，因为它快在接着上文算，而不是算得更快。
- 模型、接口格式和测量方法都没有变化：`acceptance_v021.txt` 与 `bench_convcheck_v021.txt` 就是把 0.2.0 那一节里同一套检查在这个版本上重跑一遍。

## 0.2.0 - 2026-12-01

回答开始一段一段地出来了，而且板子现在自带一个能在浏览器里直接对话的页面。

新增：

- `POST /v1/chat/completions` 接受 `"stream": true`，用 server-sent events 返回 `chat.completion.chunk` 事件：模型的推理走 `delta.reasoning_content`，正文走 `delta.content`，调用块在写的过程中走 `delta.tool_call_text`，然后是解析好的 `tool_calls` 和停止的原因，再然后是与普通回答完全相同的 `usage`、`confidence`、`timings`，外加一个 `first_token_ms`。把这些事件拼回去，得到的就是同一个请求不加 `"stream"` 时的回答，一个字都不差——`tools/stream_check.py` 会用两种方式各问一遍，文字、解析出的调用、Token 计数、置信度只要有一个不同它就报错；如果所有事件挤在一起到达而不是分批发来，它也报错。
- 这件事的代价：一个 16 Token 的问题生成 23 个 Token，客户端在请求发出后 1.9-2.2 秒看到第一段文字（板子自己报的 `first_token_ms` 是 1846-1850 ms），剩下的一个 Token 一个 Token 地到；整个回答的完成时间基本没变，还是 4.1-4.2 秒。发送本身要多花 2.0% 的生成时间——23 个 Token 共 50 ms，约合每个 Token 2 ms——输入处理一点都没变慢。这两组数在 `docs/benchmarks.md`，来自 `stream_cost_v020.txt`。
- 客户端断开，工作就停：关掉标签页会断开连接，发送失败，生成当场结束，而不是为了一个不在场的接收者把 Token 上限跑满。板子会打印 `EVT stream stopped session=… after=… ms=…`。
- `GET /` 是存在固件里的演示页（`main/web/index.html`，按字节嵌进镜像，不用 CDN、不用构建步骤）：一个会自己一个字一个字打出来的对话区，推理放在答案旁边，调用显示成它的 JSON，还有一块读设备本身的侧栏——首字延迟、每出一个 Token 就刷新的 Token/s 与 ms/Token、输入处理耗时和输入 Token 数、从对话里直接拿到的输入 Token 数、这次回答的置信度、每个 Token 用时的柱状图，以及从 `/health` 读到的内存、运行时长和版本。`GET /endpoints` 是同样的接口列表的纯文本版。
- `tests/engine_tests.c`：30 条检查，覆盖模型还没加载就会出错的那些地方——容器目录、分词器、量化点积与一份纯 C 参考实现的对比、工具调用的语法、以及每个实例各自的状态。它们需要权重和一个工具 schema，但不需要板子，CI 每次推到 main 都会跑它们。
- 权重数据不完整、或者某个张量的记录落在给定字节之外，现在会被直接拒绝（`nd_cact_open` 返回 -6），不再解析完再读到缓冲区外面去。

没变的部分：引擎、权重、以及每一个回答。同样三个问题还是 94、159、292 个字符，PC 版本与板子逐 Token 相同，生成速度的实测也还在平时的范围里——按启动不同是 98-100 ms/Token（`bench_convcheck_v020.txt`，波动范围见 `docs/benchmarks.zh-CN.md`）。

## 0.1.0 - 2026-12-01

第一个公开版本。它在 ESP32-P4 上跑 Cactus Needle 2（27 层、512 维隐层、8192 词表、13.7 MB 权重），全部常驻 PSRAM，并在局域网里回答 OpenAI 的 chat-completions 接口。

能做的事：

- 两个核下 97-99 ms/Token（10.2 Token/s）。生成受语法约束，所以 `tool_calls` 一定能解析——包括一次回答里两个调用。输入处理和生成一样贵。
- 同时服务两个客户端：8080 和 8081 各一个模型实例；只有一个请求在跑时它照样用两个核。两个客户端同时在跑时整机 11.8-12.2 Token/s。
- 记得住一段对话：端口保留自己已经解码过的 Token，所以接着问的下一轮只为新加的 Token 付时间。板上用 `!convcheck` 在完全相同的 Token 上对比过：接着上文算和重新解码一遍，回答逐字相同；走 HTTP 实测第二轮的输入处理从 9.4 秒降到 2.2 秒。
- 上电后第一件事就是连 Wi-Fi，连不上就一直重试（不是试十次就放弃）。大约 7 秒拿到地址，约 26 秒端口开始应答——那已经是读模型加预备工具前缀所需的时间。
- 与同一份引擎的 PC 版本逐 Token 一致。证明这件事的检查是 `tools/pc_check.py`（不需要硬件）和 `tools/pc_board_parity.py`（需要一块板子）。

不做的事和原因：不支持流式、不支持一次多个候选；一个请求最多 4 条消息；模型一次能看 256 个位置，工具前缀占住其中 105 个，所以一段对话大约只有 150 个 Token 深；工具集合在编译固件时定死；这块板子的内存最多放两个模型实例。

硬件给出的边界在 `docs/benchmarks.md` 里有完整数字：两个核读权重字节最高 314 MB/s，而这段内核自己的指令下限和它几乎一样高。只读权重的各段已经跑到这个值的 74-90%，做算术的各段跑到本机操作成本的 78-95%。已经实测并放弃的方向：DMA 预取、更深的装载流水线、定点 Hadamard、少做几轮 Sinkhorn、把权重常驻内部 RAM、把矩阵向量乘的浮点尾巴分给另一个核、输入处理成批、把预备好的前缀存到 TF 卡。
