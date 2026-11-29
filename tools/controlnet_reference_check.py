#!/usr/bin/env python3
"""Independent fp32 CPU reference for the h3.c ControlNet branch.

Re-implements, from VideoX-Fun (Apache-2.0) minimax_h3_transformer3d(_control).py:
MiniMaxH3TransformerBlock.forward, MiniMaxH3RotaryPosEmbed, apply_minimax_h3_rotary_emb,
MiniMaxH3ControlTransformerBlock (before_proj / after_proj) and the control-row
packing, then compares against the step-0 tensors h3 writes with H3_CONTROL_DUMP=<dir>.

Usage: python3 -I reference_check.py DUMP_DIR NATIVE_WEIGHTS.safetensors FL2VA_TRANSFORMER_DIR
"""
import json
import math
import os
import struct
import sys

import numpy as np
import torch
import torch.nn.functional as F

H, HEADS, HD, FFN, TDIM = 5376, 56, 128, 14336, 2688
torch.set_num_threads(os.cpu_count() or 8)


class Store:
    def __init__(self, files):
        self.index = {}
        for path in files:
            f = open(path, "rb")
            n = struct.unpack("<Q", f.read(8))[0]
            h = json.loads(f.read(n))
            h.pop("__metadata__", None)
            for k, v in h.items():
                self.index[k] = (path, 8 + n, v)

    def get(self, key):
        path, base, v = self.index[key]
        a, b = v["data_offsets"]
        with open(path, "rb") as f:
            f.seek(base + a)
            raw = f.read(b - a)
        if v["dtype"] == "BF16":
            arr = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
        else:
            arr = np.frombuffer(raw, np.float32)
        return torch.from_numpy(arr.reshape(v["shape"]).copy())


def bf16_file(path, shape):
    raw = np.fromfile(path, np.uint16)
    return torch.from_numpy((raw.astype(np.uint32) << 16).view(np.float32).reshape(shape).copy())


def rnd(t):  # round to bf16, back to fp32 (the engine stores every activation in bf16)
    return t.to(torch.bfloat16).to(torch.float32)


def rel(a, b):
    return float(torch.linalg.vector_norm(a - b) / torch.linalg.vector_norm(b).clamp_min(1e-30))


def rms(x, w, eps=1e-5):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def rope(positions, spatial, inv):
    p = positions.clone()
    p[:, 1:] *= spatial
    freqs = p[:, :, None].float() * inv[None, None, :]          # (S, 3, 16)
    freqs = torch.cat([freqs[:, 0], freqs[:, 1], freqs[:, 2]], -1)  # (S, 48)
    freqs = torch.cat([freqs, freqs], -1)                        # (S, 96)
    return rnd(freqs.cos()), rnd(freqs.sin())


def apply_rope(x, cos, sin):  # x (S, heads, 128)
    d = cos.shape[-1]
    xr, xp = x[..., :d], x[..., d:]
    x1, x2 = xr.chunk(2, -1)
    rot = torch.cat([-x2, x1], -1)
    xr = xr * cos[:, None, :] + rot * sin[:, None, :]
    return torch.cat([xr, xp], -1)


def block(x, w, mod, cos, sin):
    """VideoX-Fun MiniMaxH3TransformerBlock.forward; mod = per-row (S, 6, H)."""
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.unbind(1)
    S = x.shape[0]
    n = rms(x, w["norm1"]) * (1 + scale_msa) + shift_msa
    qkv = (n @ w["qkv"].T).view(S, HEADS, 3, HD)      # native: per-head [q k v]
    q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
    q = apply_rope(rms(q, w["q_norm"]), cos, sin)
    k = apply_rope(rms(k, w["k_norm"]), cos, sin)
    a = F.scaled_dot_product_attention(q.transpose(0, 1)[None], k.transpose(0, 1)[None],
                                       v.transpose(0, 1)[None])[0].transpose(0, 1).reshape(S, HEADS * HD)
    x = x + gate_msa * (a @ w["out"].T)
    n = rms(x, w["norm2"]) * (1 + scale_mlp) + shift_mlp
    h = n @ w["fc1"].T
    gate, value = h[:, :FFN], h[:, FFN:]               # native fc1 = [gate; value]
    x = x + gate_mlp * ((F.silu(gate) * value) @ w["fc2"].T)
    return x


def load_block(store, p):
    g = store.get
    return {"norm1": g(p + "norm1.weight"), "norm2": g(p + "norm2.weight"),
            "qkv": g(p + "attn.qkv_proj.weight"), "q_norm": g(p + "attn.q_norm.weight"),
            "k_norm": g(p + "attn.k_norm.weight"), "out": g(p + "attn.out_proj.weight"),
            "fc1": g(p + "mlp.fc1.weight"), "fc2": g(p + "mlp.fc2.weight")}


def main(dump, native, fl2va):
    meta = {}
    for line in open(os.path.join(dump, "meta.txt")):
        k, *v = line.split()
        meta[k] = v
    S = int(meta["sequence"][0]); V = int(meta["video_rows"][0])
    scale = float(meta["scale"][0]); spatial = float(meta["spatial_rope_scale"][0])
    T = int(meta["time_rows"][0]); count = int(meta["control_count"][0])
    kinds = dict(kv.split("=") for kv in meta["kinds"])
    TEXT, VIDEO = int(kinds["text"]), int(kinds["video"])
    segs = [tuple(int(x) for x in s.split(":")) for s in meta["segments"]]
    print(f"S={S} video_rows={V} T={T} blocks={count} scale={scale} int8={meta['int8']}")

    ctl = Store([native])
    shards = [os.path.join(fl2va, f) for f in os.listdir(fl2va) if f.endswith(".safetensors")]
    base = Store(shards)
    inv = base.get("rope.inv_freq").float()
    positions = torch.from_numpy(np.fromfile(os.path.join(dump, "positions.f64")).reshape(S, 3))
    rowmap = torch.from_numpy(np.fromfile(os.path.join(dump, "rowmap.u32"), np.uint32).astype(np.int64))
    crows = torch.from_numpy(np.fromfile(os.path.join(dump, "control_rows.f32"), np.float32).reshape(V, 96))
    x = bf16_file(os.path.join(dump, "x.bf16"), (S, H))
    time = bf16_file(os.path.join(dump, "time.bf16"), (T, TDIM))
    cos, sin = rope(positions, spatial, inv)
    report = []

    # 1. control packing + before_proj re-base
    emb = rnd(crows @ ctl.get("control_proj_in.weight").T + ctl.get("control_proj_in.bias"))
    c_rows = x.clone()
    off = 0
    for kind, a, b in segs:
        if kind == VIDEO:
            c_rows[a:b] = emb[off:off + b - a]; off += b - a
    c0 = rnd(rnd(c_rows @ ctl.get("control_blocks.0.before_proj.weight").T
                 + ctl.get("control_blocks.0.before_proj.bias")) + x)
    c_in = bf16_file(os.path.join(dump, "c_in.bf16"), (S, H))
    report.append(("c_in (proj_in + before_proj + x)", rel(c_in, c0)))

    c_free = c0
    for n in range(count):
        p = f"control_blocks.{n}."
        table_ref = rnd(time @ ctl.get(p + "adaln_proj.linear.weight").T + ctl.get(p + "adaln_proj.linear.bias"))
        table = bf16_file(os.path.join(dump, f"table_{n}.bf16"), (T, 18 * H))
        report.append((f"AdaLN table {n}", rel(table, table_ref)))
        mod = table.view(T * 3, 6, H)[rowmap]                     # (S, 6, H)
        w = load_block(ctl, p)
        c_prev = c_in if n == 0 else bf16_file(os.path.join(dump, f"c_{n-1}.bf16"), (S, H))
        c_eng = bf16_file(os.path.join(dump, f"c_{n}.bf16"), (S, H))
        c_ref = block(c_prev, w, mod, cos, sin)                   # teacher-forced
        report.append((f"control block {n} (from engine input)", rel(c_eng, c_ref)))
        wa = ctl.get(p + "after_proj.weight")
        hint_eng = bf16_file(os.path.join(dump, f"hint_{n}.bf16"), (S, H))
        report.append((f"after_proj {n} (no bias)", rel(hint_eng, c_eng @ wa.T)))
        c_free = rnd(block(c_free, w, mod, cos, sin))
        if n in (0, count - 1):
            hint_free = c_free @ wa.T + ctl.get(p + "after_proj.bias")
            report.append((f"hint {n} free-running chain", rel(hint_eng + ctl.get(p + 'after_proj.bias'), hint_free)))
            hpre = bf16_file(os.path.join(dump, f"hpre_{n}.bf16"), (S, H))
            hpost = bf16_file(os.path.join(dump, f"hpost_{n}.bf16"), (S, H))
            want = hpre.clone()
            for kind, a, b in segs:
                if kind in (TEXT, VIDEO):
                    want[a:b] = hpre[a:b] + scale * (hint_eng[a:b] + ctl.get(p + "after_proj.bias"))
            report.append((f"skip add after main block {5*n} (text+video rows)", rel(hpost, want)))
            other = [(a, b) for kind, a, b in segs if kind not in (TEXT, VIDEO)]
            untouched = max([float((hpost[a:b] - hpre[a:b]).abs().max()) for a, b in other] or [0.0])
            report.append((f"  max |change| on audio/ref/cond rows {5*n}", untouched))
        print(f"block {n} done", flush=True)

    for name, value in report:
        print(f"{name:52s} {value:.3e}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
