# Model files

[English](models.md) · [简体中文](models.zh-CN.md)

The engine runs a Cactus **Needle 2** model in the `.cact` container. Weights are not kept in this repository; they are downloaded, and identified here by size and CRC32 so a run can be matched to the file it used.

## The files

| file | bytes | CRC32 | source |
|---|---|---|---|
| `models/needle2.cact` | 13,737,807 | `0x06d7abae` | https://huggingface.co/Cactus-Compute/needle2/resolve/main/needle2.cact |
| `models/needle3.cact` | 35,335,380 | - (does not fit on this board) | https://huggingface.co/Cactus-Compute/needle3/resolve/main/needle3.cact |

`tools/get_model.sh needle2` downloads the first one into `models/`. Needle 2 weights are MIT-licensed and Needle 3 weights Apache-2.0, according to the Cactus repository; check the model page on Hugging Face for the terms in force before redistributing a copy.

## How a log names the file it ran

The firmware prints the container length and CRC32 while copying the model from flash into PSRAM:

```
EVT flash->psram 13762560 bytes in 1.266 s = 10.87 MB/s crc32=0x5ee35624
EVT trimmed 13762560 -> 13737807 bytes (container end) crc32=0x06d7abae
```

13,762,560 is what the partition read returns, rounded up to the block size; 13,737,807 is the real end of the container. The first checksum is over the padded read, the second over the trimmed container, and `0x06d7abae` is the value that identifies `models/needle2.cact`.

## Where the weights are at run time

- **The flash partition `model` at 0x1A0000** (0xD20000 bytes, see `partitions.csv`) - where `tools/flash_model.sh` puts the copy the firmware reads at start-up. Reading it takes about 1.3 s, and 1.65 s including the checksum over the copy.
- **PSRAM** - where the weights have to be while the model runs. Generation reads about 13 MB of weights per token, so anything slower than PSRAM shows up directly in tokens/second.
- **The TF card (`/sd/needle2.cact`), optional** - a spare copy, so a different model can be loaded without re-flashing (`!model card`, `!sd file write`). It is not fast enough to run from: moving 13 MB from the card into PSRAM takes 7-20 s.

`models/` is in `.gitignore`. Nothing else depends on a path outside this repository: the firmware takes the model from its own partition, and the PC harness takes a path as an argument.
