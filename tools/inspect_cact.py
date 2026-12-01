# SPDX-License-Identifier: GPL-3.0-only
"""Print the geometry and tensor directory of a .cact archive.

Usage: python inspect_cact.py <file.cact>
"""
import struct
import sys

REC_FMT = "<BBHIIIIQQII"
REC_SIZE = struct.calcsize(REC_FMT)
DTYPES = {1: "FP16", 2: "FP32", 3: "CQ", 4: "RAW", 5: "TERNARY"}

HDR_NAMES = [
    "tag", "num_tensors", "codebook_len", "kv_window", "kv_bits",
    "vocab", "out_vocab", "d_model", "num_heads", "num_kv_heads", "num_layers",
    "qk_head_dim", "v_head_dim", "max_seq_len", "hada_n", "mhc_lanes",
    "sliding_window", "global_mask_lo", "global_mask_hi", "qkv_conv_taps",
    "engram_slots", "engram_sub_dim", "num_engram_tables", "engram_conv_taps",
    "engram_conv_dilation", "engram_seed_heads", "num_engram_orders",
    "engram_orders[0]", "engram_orders[1]", "engram_orders[2]", "engram_orders[3]",
    "num_engram_sites", "engram_sites[0]", "engram_sites[1]", "engram_sites[2]",
    "engram_sites[3]", "engram_sites[4]", "engram_sites[5]", "engram_sites[6]",
    "engram_sites[7]", "engram_sites[8]", "engram_sites[9]", "engram_sites[10]",
    "engram_sites[11]", "engram_sites[12]", "engram_sites[13]", "engram_sites[14]",
    "engram_sites[15]", "rope_theta",
]


def main(path):
    blob = open(path, "rb").read()
    hdr = struct.unpack_from("<48If", blob, 0)
    print(f"file {path}  {len(blob):,} bytes")
    for name, value in zip(HDR_NAMES, hdr):
        print(f"  {name:<20} {value}")

    n_tensors = hdr[1]
    cb_len = hdr[2]
    off = struct.calcsize("<48If") + cb_len * 4
    print(f"\ncodebook {cb_len} floats at {struct.calcsize('<48If')}")
    print(f"directory {n_tensors} records x {REC_SIZE} at {off}, "
          f"ends at {off + n_tensors * REC_SIZE}")

    counts, bytes_by_dtype, groups = {}, {}, {}
    records = []
    for i in range(n_tensors):
        dtype, ndim, _pad, *shape, offset, nbytes, group, bits = struct.unpack_from(REC_FMT, blob, off + i * REC_SIZE)
        shape = tuple(s for s in shape[:ndim])
        key = DTYPES.get(dtype, f"?{dtype}") + (f"{bits}b" if dtype == 3 else "")
        counts[key] = counts.get(key, 0) + 1
        bytes_by_dtype[key] = bytes_by_dtype.get(key, 0) + nbytes
        if dtype == 3:
            groups.setdefault((group, bits), 0)
            groups[(group, bits)] += 1
        records.append((i, key, shape, offset, nbytes, group, bits))

    print("\nby dtype:")
    for key in sorted(bytes_by_dtype, key=lambda k: -bytes_by_dtype[k]):
        print(f"  {key:<10} {counts[key]:>4} tensors  {bytes_by_dtype[key]:>12,} bytes")
    print("\nquant groups:")
    for (group, bits), n in sorted(groups.items()):
        print(f"  group={group} bits={bits}  {n} tensors")

    print(f"\ntail after directory: {len(blob) - (off + n_tensors * REC_SIZE):,} bytes")
    last = max(records, key=lambda r: r[4])
    print(f"largest record: #{last[0]} {last[1]} shape={last[2]} {last[4]:,} bytes")
    for r in records[:4] + records[-4:]:
        print(f"  #{r[0]:<4} {r[1]:<8} {str(r[2]):<24} off={r[3]:<10} bytes={r[4]:>10,} group={r[5]} bits={r[6]}")


if __name__ == "__main__":
    main(sys.argv[1])
