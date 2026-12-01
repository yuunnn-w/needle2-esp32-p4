# SPDX-License-Identifier: GPL-3.0-only
"""Break a needle3 .cact archive into the pieces an MCU port has to hold, and
size every depth of the ladder with the endpoint-preserving bisection rule from
https://cactuscompute.com/blog/needle-supported-devices.

Tensors are positional; the canon order is documented in
cactus/model/export.py and pinned by tag 0x05E12A84:
  embedding | 27 records per block | 9 mHC | 2 Hadamard permutations |
  4 records per engram site | final_norm | heads.manifest | 6 head tensors |
  RAW tokenizer

Usage: python cact_sizes.py models/needle3.cact
"""
import struct
import sys

REC_FMT = "<BBHIIIIQQII"
REC_SIZE = struct.calcsize(REC_FMT)
HDR_SIZE = struct.calcsize("<48If")
TAG3 = 0x05E12A84
ORDER = [0, 19, 9, 14, 4, 6, 11, 16, 2, 7, 12, 17, 1, 3, 5, 8, 10, 13, 15, 18]


def ladder(depth):
    return sorted(ORDER[:depth])


def main(path):
    blob = open(path, "rb").read()
    hdr = struct.unpack_from("<48If", blob, 0)
    (tag, n_tensors, cb_len, kv_window, kv_bits, vocab, out_vocab, d_model,
     n_heads, n_kv, n_layers, qk_hd, v_hd, max_seq, hada_n, lanes) = hdr[:16]
    n_tables, n_sites = hdr[22], hdr[31]
    sites = [s for s in hdr[32:48] if s]
    assert tag == TAG3, f"tag {tag:#010x} is not needle3"
    print(f"{path}: {len(blob):,} bytes  {n_layers}L d={d_model} vocab={vocab} "
          f"heads={n_heads}q/{n_kv}kv qk={qk_hd} v={v_hd} ctx={max_seq} "
          f"kv_window={kv_window} kv_bits={kv_bits} engram={n_sites}sites@{sites} "
          f"tables={n_tables}x{hdr[20]}x{hdr[21]}")

    off = HDR_SIZE + cb_len * 4
    recs = []
    for i in range(n_tensors):
        dtype, ndim, _pad, *shape, offset, nbytes, group, bits = \
            struct.unpack_from(REC_FMT, blob, off + i * REC_SIZE)
        recs.append((dtype, tuple(shape[:ndim]), offset, nbytes, group, bits))

    emb = recs[0][3]
    blocks = [sum(r[3] for r in recs[1 + 27 * L: 1 + 27 * (L + 1)]) for L in range(n_layers)]
    cur = 1 + 27 * n_layers
    mhc = sum(r[3] for r in recs[cur:cur + 9]); cur += 9
    perm = sum(r[3] for r in recs[cur:cur + 2]); cur += 2
    per_site = []
    for _ in range(n_sites):
        per_site.append(sum(r[3] for r in recs[cur:cur + 4])); cur += 4
    final_norm = recs[cur][3]; cur += 1
    manifest = recs[cur][3]; cur += 1
    heads = sum(r[3] for r in recs[cur:cur + 6]); cur += 6
    tok = sum(r[3] for r in recs[cur:]); cur_end = cur

    kv = n_layers * 2 * (qk_hd + v_hd) * kv_window * (kv_bits // 8)
    print(f"\n{'component':<38}{'bytes':>14}")
    print(f"{'token embedding = output head (CQ4)':<38}{emb:>14,}")
    for L in range(n_layers):
        eng = f"  + engram site {sites.index(L)}" if L in sites else ""
        print(f"{'block ' + str(L):<38}{blocks[L]:>14,}{eng}")
    print(f"{'mHC (4 lanes, 9 tensors)':<38}{mhc:>14,}")
    print(f"{'Hadamard permutations (2x FP32)':<38}{perm:>14,}")
    for i, s in enumerate(sites):
        print(f"{'engram site @block ' + str(s):<38}{per_site[i]:>14,}")
    print(f"{'final_norm + head manifest':<38}{final_norm + manifest:>14,}")
    print(f"{'confidence head (6 tensors)':<38}{heads:>14,}")
    print(f"{'tokenizer (RAW sentencepiece)':<38}{tok:>14,}")
    print(f"{'KV cache, {kv_window} tokens int8':<38}{kv:>14,}")
    total = emb + sum(blocks) + mhc + perm + sum(per_site) + final_norm + manifest + heads + tok
    print(f"{'sum of records':<38}{total:>14,}   file {len(blob):,}")
    print(f"parameters implied: {sum(blocks) * 4 / 1e6:.1f}M CQ2 + "
          f"{emb * 2 / 1e6:.1f}M CQ4 + rest")

    print(f"\n{'depth':>5} {'blocks':<42} {'weights':>10} {'peak incl. KV/act':>20}")
    for depth in (2, 4, 8, 12, 16, 20):
        sel = ladder(depth)
        w = (emb + sum(blocks[L] for L in sel) + mhc * depth // n_layers + perm
             + sum(per_site[i] for i, s in enumerate(sites) if s in sel)
             + final_norm + manifest + heads * depth // n_layers + tok)
        kv_d = depth * 2 * (qk_hd + v_hd) * max(kv_window, 256) * (kv_bits // 8)
        print(f"{depth:>5} {str(sel):<42} {w / 1e6:>8.1f}MB {(w + kv_d) / 1e6:>18.1f}MB")


if __name__ == "__main__":
    main(sys.argv[1])
