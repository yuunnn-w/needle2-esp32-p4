# 模型文件

[English](models.md) · [简体中文](models.zh-CN.md)

引擎运行的是 Cactus **Needle 2** 模型，文件是 `.cact` 格式。权重不放在仓库里，是下载来的；这里用大小和 CRC32 标出来，这样一次跑的结果能对得上它用的到底是哪个文件。

## 用到的文件

| 文件 | 字节数 | CRC32 | 来源 |
|---|---|---|---|
| `models/needle2.cact` | 13,737,807 | `0x06d7abae` | https://huggingface.co/Cactus-Compute/needle2/resolve/main/needle2.cact |
| `models/needle3.cact` | 35,335,380 | -（这块板子放不下） | https://huggingface.co/Cactus-Compute/needle3/resolve/main/needle3.cact |

`tools/get_model.sh needle2` 会把第一个下载到 `models/`。按 Cactus 仓库的说明，Needle 2 权重是 MIT 许可，Needle 3 权重是 Apache-2.0；再分发一份副本之前，请先看 Hugging Face 上模型页面当前写的条款。

## 日志里怎么认出跑的是哪个文件

固件把模型从 flash 读进 PSRAM 时会打印容器长度和 CRC32：

```
EVT flash->psram 13762560 bytes in 1.266 s = 10.87 MB/s crc32=0x5ee35624
EVT trimmed 13762560 -> 13737807 bytes (container end) crc32=0x06d7abae
```

13,762,560 是按分区读取块对齐后的读取量，13,737,807 才是容器真正的结尾。第一个 CRC 是对补齐后的读取算的，第二个是对裁剪后的容器算的，`0x06d7abae` 才是用来确认 `models/needle2.cact` 的那个值。

## 运行时权重放在哪里

- **flash 里的 `model` 分区，起始地址 0x1A0000**（大小 0xD20000，见 `partitions.csv`）：`tools/flash_model.sh` 把要用的拷贝放在这里，固件启动时读它。读出来大约 1.3 s，连同对这份拷贝做校验一共 1.65 s。
- **PSRAM**：模型跑起来时权重必须放在这里。每生成一个 Token 要读约 13 MB 权重，用比 PSRAM 更慢的存储，Token/s 会直接掉下去。
- **TF 卡（`/sd/needle2.cact`），可选**：放一份备用拷贝，换模型时不必重新烧分区（`!model card`、`!sd file write`）。它慢到不能直接拿来跑：把 13 MB 从卡里搬进 PSRAM 要 7-20 s。

`models/` 写在 `.gitignore` 里。仓库之外的路径没有别的东西被依赖：固件从自己的分区取模型，PC 版本把路径当参数传进去。
