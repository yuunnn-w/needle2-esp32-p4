# Needle 2 运行在 ESP32-P4 上

[English](README.md) · [简体中文](README.zh-CN.md) · [版本记录](CHANGELOG.zh-CN.md)

[![ci](https://github.com/yuunnn-w/needle2-esp32-p4/actions/workflows/ci.yml/badge.svg)](https://github.com/yuunnn-w/needle2-esp32-p4/actions/workflows/ci.yml)

这是一个在 ESP32-P4 模组上运行 Cactus **Needle 2** 模型的推理引擎：27 层、512 维隐层、4 条 mHC lane、8192 词表，全部放在 PSRAM 里，在 400 MHz 双核 RISC-V 上每秒生成约 10 个 Token，没有加速器，也没有浮点向量指令。

它对外提供和 Cactus 官方 `cactus/server.py` 一样的 HTTP 接口，所以按 Cactus 写的客户端可以直接连这块板子，拿回文本和解析好的 `tool_calls`。它还有一个串口控制台，能直接提问，也能测自己的速度。

```
$ curl http://192.168.0.126:8080/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"needle2","max_tokens":96,
         "messages":[{"role":"user","content":
           "turn off the bathroom lights and set the living room to 45 percent"}]}'

{"id":"chatcmpl-584","object":"chat.completion","created":1796081538,"model":"needle2",
 "choices":[{"index":0,"message":{"role":"assistant","content":null,
   "reasoning_content":"\nbathroom -> room 'bathroom', off -> percent 0; living room -> room 'living_room', 45 percent -> percent 45\n",
   "tool_calls":[{"id":"call_0","type":"function","function":
     {"name":"set_brightness","arguments":"{\"room\":\"bathroom\",\"percent\":0}"}},
    {"id":"call_1","type":"function","function":
     {"name":"set_brightness","arguments":"{\"room\":\"living_room\",\"percent\":45}"}}]},
  "logprobs":null,"finish_reason":"tool_calls"}],
 "usage":{"prompt_tokens":23,"completion_tokens":81,"total_tokens":104},
 "confidence":0.9944,
 "timings":{"prefill_ms":2287,"decode_ms":10286,"decode_tokens_per_second":7.87}}
```

答案是调用时 `content` 为 null；模型只推理、不调用任何工具时 `finish_reason` 是 `stop`。上面就是板子实际返回的内容，跑一遍 `examples/curl.sh` 就能看到。`confidence` 还能看出回答有没有被截断：同一个请求把上限设成 64 个 Token，结果就是 `finish_reason: length`、没有 `tool_calls`、置信度只有 0.0002。

## 速度

下面每个数字都是在这块板子上测出来的；每一项的来源文件都在 `docs/benchmarks.md` 里指名。

| 场景 | 实测 |
|---|---|
| 两个核生成 | 98-99 ms/Token（10.1-10.2 Token/s），从空缓存开始生成 12 个 Token |
| 只用一个核 | 126 ms/Token |
| 生成 81 个 Token（缓存接近装满） | 7.8-7.9 Token/s |
| 一个短请求（16 个输入 Token + 23 个生成 Token） | 输入处理 1.6 s，生成 2.5 s |
| 两个客户端同时，各用一个端口 | 各自 172-213 ms/Token；两边都在生成时整机 11.8-12.2 Token/s；一对相同请求的总用时缩短到 1.19-1.31 倍；任何请求都不用排在别人后面 |
| 同一轮对话的第二轮，接着这个端口已经解码过的 Token | 59 个输入 Token 里 39 个不用再解码：输入处理从 8.7 秒降到 3.0 秒，回答完全相同（`convcheck_shipped.txt`） |
| 从上电到模型可用 | 2.2 s，其中 1.65 s 是把权重从 flash 读进 PSRAM |
| 工具说明前缀只在启动时处理一次 | 9.7-9.9 s（105 个位置），之后的请求都不用再付这笔时间 |

`docs/benchmarks.md` 把一个 Token 拆成各段分别计时，并和这块芯片能达到的速度逐项对比；`docs/accuracy.md` 说明用整数快速内核换来了多少速度、代价是置信度数字上的多少差别，以及哪些结果在 PC 和板子之间是完全一样的。里面每个数字都写明了是哪次运行测出来的；那些串口记录本身留在做测量的那台机器上（`docs/evidence/` 不发布，里面有局域网地址和本机路径），而产出它们的命令全都在这个仓库里。

## 需要的东西

- 一块带 PSRAM 的 ESP32-P4。开发用的是 Waveshare ESP32-P4-Module-DEV-KIT（16 MB flash、32 MB PSRAM）。`sdkconfig.defaults` 把 PSRAM 设为 HEX 250 MHz，这是这颗器件支持的最高档：同一块板子上实测，比 80 MHz 值三成的解码速度，从 250 降到 200 MHz 要损失 4%（曲线在 `docs/benchmarks.zh-CN.md`）。
- 针对 `esp32p4` 的 ESP-IDF v6.1.1（用 `eim` 安装），以及一个带 `esptool` 和 `esp_idf_monitor` 的 Python，用来烧录和看控制台。CI 也钉在这个版本：同一个次版本的新补丁会编出更大的二级 bootloader，放在分区表标准偏移（0x8000）前面就装不下了。想用更新的 IDF，就把 `CONFIG_PARTITION_TABLE_OFFSET`（以及 `partitions.csv` 里的 `nvs`）往后挪，然后整张分区表重新烧一遍。
- 板子的网络来自模组上的 ESP32-C6，通过 SDIO 由 [ESP-Hosted](https://github.com/espressif/esp-hosted) 驱动，P4 本身没有射频。依赖写在 `main/idf_component.yml`。
- PC 对照版本只需要任何支持 C99 的编译器。它能在 GCC（`-Wall -Wextra -Wshadow -Werror`，无告警）和 Visual Studio 下构建。整个项目里只有 `components/needle/port/esp32p4/` 与指令集有关，引擎本身是不含平台头文件的纯 C，可以在 PC 上原样编译运行。

## 编译、烧录、运行

```bash
tools/get_model.sh needle2          # 把 13.7 MB 模型下载到 models/
tools/build.sh                      # 编译 esp32p4 版本
tools/flash.sh                      # 程序烧到 COM8 的 0x20000（PORT=COM9 可改端口）
tools/flash_model.sh                # 模型烧到它自己的分区 0x1A0000
tools/measure.sh                    # 复位、跑两次速度测试、打印分段耗时
```

### 用发布的固件

发布页（`…/releases`）里带的是这张分区表需要的三个二进制文件，还有一份写着地址的 `FLASHING.txt`：

```bash
esptool --chip esp32p4 -p COM8 -b 460800 write-flash \
    0x2000  bootloader.bin \
    0x8000  partition-table.bin \
    0x20000 needle2_p4.bin
```

权重不在发布包里（它来自 Cactus，尺寸和 CRC 记在 `docs/models.md`）；把仓库检出之后用 `tools/flash_model.sh` 就能把它烧进自己的分区。发布的固件里没有内置网络——用 `!wifi <SSID> [PASSWORD]` 配一次，或者像下面那样在自己的机器上放一个 `main/wifi_local.cmake` 再编译。启动横幅里的 `app x.y.z` 和 `GET /health` 里的 `app_version` 会报出板子上跑的是哪个构建，所以发布和设备上能对得上。

### 它启动时用的网络

板上电后第一件事就是连 Wi-Fi，比读权重还早，联网和装载模型是同时进行的，大约 7 秒后就有地址了。如果路由器还没起来，它不会放弃：先快速试 10 次，之后每 15 秒再试一次，一直试下去，所以先于路由器上电的板子会自己回来。

给网络两种方式：

```bash
cp main/wifi_local.example.cmake main/wifi_local.cmake   # 然后把你的 SSID 和密码写进去
```
`main/wifi_local.cmake` 被 .gitignore 忽略，所以凭据只编译进你本机做的固件，仓库里没有任何私密信息。没有这个文件时构建会先写一个空白的，固件就等控制台配网；把内容填上，下一次构建就会带上。

```
!wifi 我的SSID 我的密码      # 存进板子的 NVS，优先级高于内置的
!wifi hex:<UTF-8 名字的十六进制> <密码>   # 名字里有非 ASCII 时用这个，终端会把输入重新编码
!wifi clear             # 清掉 NVS，退回固件里编译进去的那组
```

`!net` 会报告地址、网络名、以及凭据来自哪里（`creds=compiled` 或 `creds=nvs`）。板子会打印自己的地址（`needle_net: got ip 192.168.0.126`）。然后：

```bash
BOARD=192.168.0.126:8080 examples/curl.sh
examples/chat.py --host 192.168.0.126:8080 "dim the kitchen lights to 30 percent"
```

## HTTP 接口

| 接口 | 作用 |
|---|---|
| `GET /` | 演示页：一个对话输入框、工具调用，以及一块实时显示设备在做什么的面板（页面存在固件里，不依赖任何外部资源） |
| `GET /endpoints` | 同样的接口列表，纯文本，给终端用 |
| `GET /health` | 是否就绪、固件版本（`app_version`）、剩余内存、IP、时钟是否已同步、当前有几个模型实例和几个端口 |
| `GET /v1/models` | 模型信息、它的 `max_new_tokens`、它能调哪些工具，以及它的上下文（`positions`、`prefix_positions`） |
| `POST /v1/chat/completions` | 读取 `messages`、`max_tokens`、`stream`；返回 `content`、`tool_calls`、`reasoning_content`、`usage`、`finish_reason`，以及本引擎的 `confidence` 和 `timings` |

消息和响应的结构就是 OpenAI chat-completions 的结构，只是一个够得着设备能力的子集：一次一个候选；`temperature`、`n`、`top_p`、`stop`、`tools`、`tool_choice` 会被接受但忽略——解码是确定的，工具集合在编译固件时就定死了，因为 schema 是预备前缀的一部分。`GET /v1/models` 会报出这块板子带的工具，客户端可以查而不是猜。上面五个路径之外的请求都是 404。没有鉴权，也没有 TLS：这台服务器是给一个你已经信任的网络用的。

服务器同时监听 `8080` 和 `8081`，一个端口对应一个模型实例（由 `NEEDLE_SESSIONS` 控制，默认为 2；运行时 `!sessions 1|2` 可以改变，第二个端口也随之打开或关闭）。一个端口做不到同时处理两个请求：esp_http_server 每个实例只有一个任务，处理请求时就不可能再接收下一个。有两个端口时，独占运行的那个请求会用两个核，两个请求同时在跑时各自用一个核。

### 流式输出

`"stream": true` 用 `text/event-stream` 返回，事件形状就是 OpenAI 的 chunk：

```bash
curl -N http://192.168.0.126:8080/v1/chat/completions -H 'Content-Type: application/json' \
     -d '{"model":"needle2","stream":true,"max_tokens":96,
          "messages":[{"role":"user","content":"dim the kitchen lights to 30 percent"}]}'

data: {"id":"chatcmpl-73",…,"choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}
data: {"id":"chatcmpl-73",…,"delta":{"tool_call_text":"[{\"name\":\"set"}}…
data: {"id":"chatcmpl-73",…,"delta":{"tool_calls":[{"id":"call_0",…}]},"finish_reason":"tool_calls"}]}
data: {"id":"chatcmpl-73",…,"choices":[],"usage":{…},"confidence":0.9994,
       "timings":{"first_token_ms":1848,"prefill_ms":1600,"decode_ms":2553,…}}
data: [DONE]
```

模型写的 `<think>` 段按 `delta.reasoning_content` 流出，普通文字按 `delta.content` 流出，都是边生成边发。调用块故意出现两次：`delta.tool_call_text` 把它的字符实时带出来（页面上看着它一个字一个字打出来就是靠这个），解析好的 `tool_calls` 数组放在最后一个内容事件里，也就是非流式回答放它的地方。只认标准字段的客户端照样能实时拿到推理和正文，最后还能拿到结构化的调用。最后一个事件带着与非流式回答相同的 `usage`、`confidence`、`timings`，另外多一个 `first_token_ms`。

`tools/stream_check.py` 会用两种方式问板子同一个问题；除非流式拼回来的答案与非流式逐字符相同、事件确实是一个个到达（而不是攒完再吐）、两边的数字一致，否则它返回失败。

代价是多少：生成时间多花 2.0%，也就是每个 Token 约 2 ms，输入处理完全不变。一个 23 个 Token 的回答，客户端在整段请求 4.1-4.2 秒里有 1.9-2.2 秒就能看到第一段文字，而不是等到最后才拿到全部。测量的两边都在 `docs/benchmarks.md` 里。客户端中途走掉不会为剩下的部分付时间：发送一失败，生成就停，板子上会记一条 `EVT stream stopped`。

### 演示页

`GET /` 返回一个自包含的 HTML（不用 CDN、不用构建、不引外部字体）：ChatGPT 风格的对话区，推理折叠在答案旁边，工具调用显示成它的 JSON；侧栏的数来自设备本身——首字延迟、每出一个 Token 就刷新的 Token/s 与 ms/Token、输入处理耗时和输入 Token 数、有多少输入 Token 是对话里已解码过所以不再解码、这次回答的置信度、每个 Token 用时的柱状图，还有从 `/health` 轮询到的内存、运行时长和版本。面板里每个数都是设备针对这次请求自己报出来的；在同一个端口接着问第二句，`reused` 就是它不用再解码的那部分。`page_two_turn_v021.txt` 就是在页面里连问两句的记录：第二句的 78 个输入 Token 里有 60 个是复用的，所以它的输入处理只花了 1.9 秒。

下面还有一节是这段对话本身：它占了模型上下文窗口的多少，用一根条画出来，其中工具前缀和端口为你解码过的部分是分开显示的，另外还有轮数和“在开始丢弃最早那些没被钉住的 Token 之前还剩多少位置”。这些数来自 `/v1/models`（`context.positions`、`context.prefix_positions`）和每次回答里的 `usage`。标题栏上的 “New conversation” 是重新开始：页面不再带上上面那些轮次，面板也复位。

每条回答下面都有一行自己的数据，两种单位都给：

```
prefill 1909 ms (40.9 tok/s, incl. reused) · decode 6875 ms (7.3 tok/s) · 50 tokens ·
first token 2509 ms · confidence 0.8709 · 60 prompt tokens reused, not decoded again
```

输入处理的速度超过这台机器本身的约 10 Token/s 时会被标成 `incl. reused`——它快是因为接着上文算，不是因为设备变快了。

页面就是 `main/web/index.html`，编译时嵌进固件，返回的字节和仓库里的文件完全一致。

### 多轮对话

`messages` 按顺序全部读取，不是只看最后一条：一个请求可以把之前的几轮一起带上，端口会带着这段历史回答。每个端口记得自己已经解码过的 Token，所以接着问的下一轮只为新加的 Token 花时间，前面的轮次不再重跑。`usage.prompt_tokens_details.cached_tokens` 就是它省下的 Token 数。

只有请求里的对话和这个端口已经解码的 Token 一字不差时才复用，客户端把同一个端口给出的回答原样带回来就是这种情况。历史被改写、这个端口中间跑过测试或另一段对话、或者客户端改了助手说过的话，都会退回到重新解码，结果不变，只是慢。`docs/benchmarks.zh-CN.md` 里有第二轮带复用和不带复用的实测耗时；串口命令 `!convcheck` 证明“从记下的 Token 接着算”和“把这些 Token 重新算一遍”得到的回答逐 Token 相同。

最后一条消息必须来自 user。一个请求最多带 4 条消息，一条消息的正文最长 2048 字节，整个请求体最长 6 KB——超了就返回 400，不会把提示截短了再回答。`system`、`tool`、`function` 这几种角色不在本模型的提示格式里（工具 schema 在启动时就已经渲染固定），带上它们的请求同样返回 400。模型一次能看 256 个位置，工具前缀固定占住其中 105 个，所以同时留在缓存里的对话大约只有 150 个 Token——这两个数都在 `GET /v1/models` 的 `context.positions` 和 `context.prefix_positions` 里，客户端可以自己算还剩多少，不用写死。再长就会像单个长请求一样，由引擎的定长窗口丢掉最早那些没被钉住的内容；一段对话超过一个端口能记下的 1024 个 Token 时，它就不再记了。

## 改动怎么验收

下面两条不需要硬件，也正是持续集成在每次推到 main 时跑的（`.github/workflows/ci.yml`）：用 ESP-IDF 构建固件、在 PC 上编译同一份引擎并把回答与 `tests/expected/` 比对、以及检查文档的规则。动手之前先把这两条跑过：

```bash
python3 tools/pc_check.py --build            # 编译 PC 版，并比对记录下来的三个回答
python3 tools/check_docs.py                  # 文档自己承诺的那几条
```

其余的必须要有设备。下面五条只读取板子的结果，只要结果和上次不一样就返回非零。改动引擎前后都要跑一遍。

```bash
tools/measure.sh                                              # 速度测试 + 自检的回答和置信度
python tools/pc_board_parity.py --host 192.168.0.126:8080    # PC 和板子逐字符比对
python tools/http_matrix.py --host 192.168.0.126:8080 --rounds 5
python tools/two_clients.py --host 192.168.0.126             # 两个端口问同一件事，两个客户端同时请求
python tools/multi_turn.py --host 192.168.0.126              # 一段对话分两次请求，只问同一个端口
```

串口上再跑一次 `!convcheck`：同一段两轮对话，一个端口接着已记下的 Token 回答，另一个把这些 Token 重新解码一遍，两者必须一致。

这几条命令各检查什么、以及什么样的改动算安全，写在 `CONTRIBUTING.zh-CN.md` 里。

这些命令应当报告：三个回答在 PC 和板子之间逐字符相同（94、159、292 个字符）；15 个请求重复五轮每次结果都一致，前后内存只差几百字节；两个端口对同一个请求给出完全相同的回答；同一个端口的第二轮复用了第一轮的 Token，比没有这些 Token 可复用的那个端口明显快，回答不变。

## 串口控制台

直接输入文字就是一个请求。命令：

```
!bench [n]      速度测试和各段耗时
!convcheck      两个端口跑同一段两轮对话：一个接着已记下的 Token 回答，另一个把这些 Token
                重新解码，两者回答必须逐 Token 相同
!conv 0|1       是否在串口里说明一段对话为什么没有复用
!sessions 1|2   内存里放几个模型实例：1 让每个请求都用两个核，2 可以同时服务两个客户端
!cores 1|2      开关“把矩阵的行分给两个核”这个优化
!sink [n]       门控里的 Sinkhorn 做几轮（20 与模型一致）
!two [n]        两个模型实例同时生成，各占一个核，并报告多一个实例要占多少内存
!free           内存报告
!think 0|1      显示或隐藏模型的推理过程
!net、!wifi     网络状态和密码配置
!model card|flash、!sd ...     从 TF 卡或 flash 读取权重
!micro、!fwht、!quant、!log、!arith、!stages、!libm、!dma、!cq ...
                只用于测量：单独测某个内核、某个阶段、内存带宽、各平台数学库给出什么值、
                某条计算路径用的是哪个内核
```

## 目录结构

```
VERSION                  版本号：写进固件的应用描述、启动横幅、/health
CHANGELOG.md             每个版本包含什么（中文版 CHANGELOG.zh-CN.md）
.github/workflows/ci.yml 推到 main 时跑什么（见“改动怎么验收”）
tests/expected/          PC 检查用来比对的回答
CMakeLists.txt           ESP-IDF 工程入口（仓库根目录就是工程目录）
partitions.csv           分区表：程序在 0x20000，模型在 0x1A0000
sdkconfig.defaults       新克隆时生成 sdkconfig 的依据（PSRAM、网络、会话数等）
main/                    固件：启动、读模型、串口控制台、HTTP 服务器
                         （wifi_local.example.cmake 是给本机镜像内置网络的模板；
                          你复制出来的那个不被跟踪）
components/needle/       引擎：可移植 C 在 src/ 和 include/，
                         手写的 PIE 汇编在 port/esp32p4/
host/                    PC 版本，同一个引擎，单线程，用来对照
examples/                curl.sh、chat.py
tools/                   build.sh、flash.sh、flash_model.sh、get_model.sh、measure.sh、
                         pc_check.py（不需要硬件的回归检查，CI 跑的就是它）、
                         check_docs.py（文档要守住的那几条规则）、
                         http_matrix.py、two_clients.py、multi_turn.py、
                         pc_board_parity.py、ab.sh（板子上做 A/B）、sinktest.c，以及检查 .cact 文件的脚本
docs/                    benchmarks.md、accuracy.md、models.md（每个都有 .zh-CN.md 中文版），
                         evidence/ 存放每个数字所指的本地记录；这个目录不发布
```

`tools/` 放的是用户会直接运行的脚本；只为了核实某句话而存在的测量也放在同一处。编译产物（`build/`、`build-host*/`）、下载的权重和串口日志都在 `.gitignore` 里。

`cmake -S host -B build-host && cmake --build build-host` 不需要任何 Espressif 代码就能在 PC 上编译运行引擎。把板子的输出和另一份实现逐字比对，靠的就是它。

## 可选开关

| 开关 | 作用 |
|---|---|
| `!cq lut` | 把权重按浮点查表解开，不再用整数内核：慢 1.87 倍，置信度差 1e-4 |
| `-DND_SINK_LIBM_LOG=ON` | Sinkhorn 里的对数改用 C 库的 `logf`：每个 Token 慢约 1 ms，置信度差 1e-4 |
| `!sink <n>`、`--sink <n>`、`-DND_SINKHORN=<n>` | 让门控少做几轮 Sinkhorn。实测：快 1.2%，答案变差，所以仍用 20 轮 |
| `-DND_ROPE_EXACT=OFF` | 旋转表改回用 `powf` 计算。默认只用 IEEE 标准保证精确的运算来构造它，这样 PC 和板子上的表完全一致，而且不额外花时间 |
| `-DND_ROPE_F64=ON` | 每个 Token 的 `cos`/`sin` 用双精度计算。这样旋转相关的计算在两个平台上完全一致，代价是每个 Token 慢 0.8 ms，而且报告出的置信度变低 |
| `-DNEEDLE_NO_FMA=ON` | 关闭“乘加合并”，走 PC 上那种算法。每个 Token 慢 4 ms，报告出的置信度反而比默认值低 |

后三项的测量过程和结论写在 `docs/accuracy.md`。这里只说结论：置信度不是质量刻度，因为模型自己的归一化迭代会把 1e-7 的算术差异放大成 1e-4 的读数变化，方向还不固定。这些开关下始终不变的是答案本身：同样的 Token、同样的工具调用、同样的参数。

## 状态

已在硬件上验证：从 flash 把模型读进 PSRAM；在工具语法约束下生成（`tool_calls` 能正确解析，一次回答里两个调用也对）；在局域网里连续多次请求结果一致、内存不增长；与 PC 实现的回答逐字相同；两个客户端同时使用；同一段对话分多次请求时接着已解码的 Token 继续，并且和把这些 Token 重新解码一遍得到的回答逐字相同；三种编译器下都能干净构建。

已知限制：

- 解码速度由“从 PSRAM 读权重的速度”决定，不是代码写得不够快：只负责读权重的几段已经跑到实测带宽上限的 74-90%，和数据已经在缓存里时同一内核的成本只差 3%。分段数字在 `docs/benchmarks.md`。
- 最多放两个模型实例：第二个要占 5.5 MB PSRAM，并让连续可用的内部内存只剩 94 KB。三个请求分到两个核上只是把同样的活切得更碎，不会更快。
- 输入处理没有做批量。输入 Token 和生成 Token 一样贵。按本引擎实际跑的内核来数，成批能共用的只有读权重和取每组的常数这两块，大约是每个输入 Token 101 ms 里的 4 ms——因为掩码好的权重存不住，没法等下一个 Token 来乘——而且要把整个前向计算重写；指令数的计算在 `docs/benchmarks.zh-CN.md`。同一轮对话后加的轮次已经不再重解码前面的 Token（见上面的 `cached_tokens`），但一段长输入的第一轮仍然要按每个 Token 付全款。
- 模型没写推理就直接回答的那一轮，客户端原样带回来时认不出来，所以包含这种回答的对话会重新解码，而不是接着上文算：用 JSON 里的字段重建不出模型当初真正写出的那串字节。正常的回答（先推理、再调用）能认出来，`multi_turn.py` 测的就是这条路。
- 置信度这个数和编译方式有关（同一个回答板子报 0.9994、PC 报 0.9995），要连同产生它的编译方式一起看。
- 校时依赖能访问到的 NTP 服务器，取不到时 `created` 是 0。这块模组上的 ESP-Hosted 协处理器会报一个版本不匹配的告警，但功能正常。
- Needle 3 在这块板子上放不下：它的 engram 表占权重的一半以上，和缓存窗口一起超出可用内存。见 `docs/models.md`。

## 许可

GNU 通用公共许可证 v3.0，见 `LICENSE`。`components/needle` 里的引擎来自 [needle-2-esp32](https://github.com/andrisgauracs/needle-2-esp32)，那是 Apache-2.0 许可；这部分保留原来的许可和署名，合并后的整体按 GPL-3.0 分发（Apache-2.0 与 GPL-3.0 相容）。容器格式、量化方式和接口形态按 [Cactus](https://github.com/cactus-compute/cactus) 的定义；`NOTICE` 写清了每一部分的来源。模型权重是从 Cactus Compute 另行下载的，不包含在这个许可证里，遵循其模型页上写的条款。
