# 参与开发

[English](CONTRIBUTING.md) · [简体中文](CONTRIBUTING.zh-CN.md)

## 动手之前先跑一遍

先跑不需要设备的那三条——它们正是每次推到 main 时持续集成会跑的：

```bash
python3 tools/pc_check.py --build      # PC 上编译同一份引擎，回答与 tests/expected/ 比对
./build-host/engine_tests models/needle2.cact tools/lights.json  # 引擎自己的检查
python3 tools/check_docs.py            # 文档自己定的那几条规则
```

再接着跑接了板子的部分：

```bash
tools/build.sh && tools/flash.sh && tools/measure.sh
python tools/pc_board_parity.py --host <board>:8080
python tools/http_matrix.py --host <board>:8080 --rounds 3
python tools/two_clients.py --host <board>
python tools/multi_turn.py --host <board>
python tools/stream_check.py --host <board>:8080
```

串口上再跑一次 `!convcheck`：同一段两轮对话用两种方式回答——一个端口接着自己已经解码过的 Token 继续，另一个把这些 Token 重新解码一遍——然后比对两者的回答。

改动前后各跑一次。如果 `README.md` 或 `docs/` 里的某个数字因为你的改动变了，把那次的输出存到 `docs/evidence/`，并在文档里写出文件名——这个目录不发布，里面的记录也不发布。文档里每个数字都指明了它来自哪次运行；没有对应运行的说法不要加，用上面这些命令重测不出来的说法也不要加。

## 什么改动是安全的

- 各元素互不影响的工作（归一化里的缩放、激活函数、矩阵的每一行）可以分给两个核，结果每一位都相同，所以只看速度就可以决定要不要。
- 要把结果加起来的工作（点积、softmax、归一化里的求和）必须留在一个核上。两个半和相加就是换了加法顺序，而在这个模型上这会改变答案：mHC 的 Sinkhorn 会把 1e-7 的差别放大成模型自述置信度上 1e-4 的变化。
- 任何改动舍入方式、超越函数、或者 Sinkhorn 轮数的做法，都是在换模型。做了这样的改动，要把 PC 和板子上得到的回答文本和置信度一起写出来，不能只给速度数字。
- 一个端口接着上一轮对话往下答时，用的是它自己留下的那些 Token。只有请求的 Token 和留下的一字不差、而且模型还停在那些 Token 结束的位置（这就是检查 `conv_pos`/`conv_egpos`/`conv_hist` 的原因）才能这样接。改动会话保存的东西（启动时预备好的前缀、`nd_model_rewind`、`nd_model_rewind_conf`、记进 `conv[]` 的 Token），都要让 `!convcheck` 仍然报 `same_ids=1 same_answer=1`。
- 速度测量本身带 ±1% 的不确定度。只有同一次启动里连续测两组数据才算证据，见 `docs/benchmarks.zh-CN.md` 的“这些数字有多稳定”。

## 一些约定

- `components/needle/` 里只有可移植 C，以及它 `port/` 目录下针对 ESP32-P4 的汇编。`src/` 里不允许包含任何 Espressif 头文件——PC 版本能作为对照靠的就是这一点。
- 本机想带着自己的网络编译，就把 `main/wifi_local.example.cmake` 复制成 `main/wifi_local.cmake`。这个文件被 git 忽略，提交里不该出现 SSID 或密码；`docs/evidence/` 里的记录一律把网络名写成 `<network>`。
- 板端的五项检查（`pc_board_parity`、`http_matrix`、`two_clients`、`multi_turn`、`stream_check`）和 `!convcheck` 必须一直可用，它们就是这个项目的测试。
- 注释写的是“为什么这样做”以及依据哪次测量。数字变了，注释和引用它的文档都要一起改。
- 文档写人话：说清测了什么、由此得出什么。不要写成开发记录，也不要把小于测量不确定度的差别当成结论。
