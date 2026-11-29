#!/usr/bin/env python3
"""Convert MiniMax-H3-Fun-Controlnet-Union-2.0 (VideoX-Fun / diffusers names) into the
native h3.c block layout, bit-exact (rows are only permuted, never re-rounded).

Inverse of VideoX-Fun `minimax_h3_conversion.py` (Apache-2.0, aigc-apps/VideoX-Fun):
  * to_q/to_k/to_v  -> attn.qkv_proj, rows per-head interleaved [h0: q k v, h1: q k v, ...]
  * ff.net.0.proj   = [value; gate]  -> mlp.fc1 = [gate; value]
  * to_out.0 -> attn.out_proj, ff.net.2 -> mlp.fc2, norm_q/k -> q_norm/k_norm
  * control_proj_in [5376, 196] -> [5376, 96]: columns 96..195 are the inpaint mask channels,
    zero-padded for pose/canny/... control, so they never contribute.
before_proj / after_proj / adaln_proj keep their names.

Usage: python3 -I convert_controlnet.py SRC.safetensors DST.safetensors
       python3 -I convert_controlnet.py --int8-rest NATIVE.safetensors DIR/control-rest.safetensors
         (everything of the native file except the four int8-exported matrices per block;
          the matrices come from H3_CONTROL_EXPORT_INT8=DIR, see h3_dit.c control_export_int8)
"""
import json
import struct
import sys

import numpy as np

HEADS, HEAD_DIM, HIDDEN, FFN = 56, 128, 5376, 14336
INNER = HEADS * HEAD_DIM
VIDEO_PATCH = 96


def read_header(path):
    f = open(path, "rb")
    n = struct.unpack("<Q", f.read(8))[0]
    h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return f, h, 8 + n


def main(src, dst):
    f, h, base = read_header(src)
    mm = np.memmap(src, dtype=np.uint8, mode="r")

    def raw(key):
        v = h[key]
        a, b = v["data_offsets"]
        dt = {"BF16": np.uint16, "F32": np.float32}[v["dtype"]]
        return v["dtype"], np.frombuffer(mm[base + a: base + b], dtype=dt).reshape(v["shape"])

    blocks = sorted({int(k.split(".")[1]) for k in h if k.startswith("control_blocks.")})
    out = []  # (name, dtype, array-producer)
    rename = {
        "norm1.weight": "norm1.weight",
        "norm2.weight": "norm2.weight",
        "attn.norm_q.weight": "attn.q_norm.weight",
        "attn.norm_k.weight": "attn.k_norm.weight",
        "attn.to_out.0.weight": "attn.out_proj.weight",
        "ff.net.2.weight": "mlp.fc2.weight",
        "adaln_proj.linear.weight": "adaln_proj.linear.weight",
        "adaln_proj.linear.bias": "adaln_proj.linear.bias",
        "before_proj.weight": "before_proj.weight",
        "before_proj.bias": "before_proj.bias",
        "after_proj.weight": "after_proj.weight",
        "after_proj.bias": "after_proj.bias",
    }
    used = set()
    for n in blocks:
        p = f"control_blocks.{n}."

        def qkv(p=p):
            parts = [raw(p + f"attn.to_{x}.weight")[1].reshape(HEADS, HEAD_DIM, HIDDEN) for x in "qkv"]
            return np.ascontiguousarray(np.concatenate(parts, axis=1).reshape(3 * INNER, HIDDEN))

        def fc1(p=p):
            w = raw(p + "ff.net.0.proj.weight")[1]
            value, gate = w[:FFN], w[FFN:]
            return np.ascontiguousarray(np.concatenate([gate, value], axis=0))

        out.append((p + "attn.qkv_proj.weight", "BF16", [3 * INNER, HIDDEN], qkv))
        out.append((p + "mlp.fc1.weight", "BF16", [2 * FFN, HIDDEN], fc1))
        used |= {p + f"attn.to_{x}.weight" for x in "qkv"} | {p + "ff.net.0.proj.weight"}
        for a, b in rename.items():
            if p + a in h:
                dt, arr = raw(p + a)
                out.append((p + b, dt, list(arr.shape), (lambda arr=arr: arr)))
                used.add(p + a)

    dt, w = raw("control_proj_in.weight")
    assert dt == "F32" and w.shape == (HIDDEN, 196), w.shape
    out.append(("control_proj_in.weight", "F32", [HIDDEN, VIDEO_PATCH],
                lambda w=w: np.ascontiguousarray(w[:, :VIDEO_PATCH])))
    dt, b = raw("control_proj_in.bias")
    out.append(("control_proj_in.bias", "F32", [HIDDEN], lambda b=b: b))
    used |= {"control_proj_in.weight", "control_proj_in.bias"}
    left = sorted(set(h) - used)
    if left:
        sys.exit(f"unconverted tensors: {left}")

    size = {"BF16": 2, "F32": 4}
    header, offset = {}, 0
    for name, dt, shape, _ in out:
        nbytes = int(np.prod(shape)) * size[dt]
        header[name] = {"dtype": dt, "shape": shape, "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    header["__metadata__"] = {
        "format": "h3c-native",
        "source": "MiniMax-H3-Fun-Controlnet-Union-2.0 (MiniMax H3 Community License)",
        "control_blocks_places": ",".join(str(5 * n) for n in blocks),
        "control_apply_audio": "false",
    }
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * ((-len(hb)) % 8)
    with open(dst, "wb") as o:
        o.write(struct.pack("<Q", len(hb)))
        o.write(hb)
        for name, dt, shape, make in out:
            arr = make()
            assert list(arr.shape) == shape, (name, arr.shape, shape)
            o.write(arr.tobytes())
            print(f"{name} {dt} {shape}", flush=True)
    print(f"wrote {dst}: {len(out)} tensors, {offset} bytes")


def int8_rest(native, dst):
    f, h, base = read_header(native)
    skip = ("attn.qkv_proj.weight", "attn.out_proj.weight", "mlp.fc1.weight", "mlp.fc2.weight")
    keep = [k for k in h if not k.endswith(skip)]
    header, offset = {}, 0
    for k in keep:
        a, b = h[k]["data_offsets"]
        header[k] = {"dtype": h[k]["dtype"], "shape": h[k]["shape"], "data_offsets": [offset, offset + b - a]}
        offset += b - a
    header["__metadata__"] = {"format": "h3c-native-int8-rest"}
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * ((-len(hb)) % 8)
    with open(dst, "wb") as o:
        o.write(struct.pack("<Q", len(hb)))
        o.write(hb)
        for k in keep:
            a, b = h[k]["data_offsets"]
            f.seek(base + a)
            o.write(f.read(b - a))
    print(f"wrote {dst}: {len(keep)} tensors, {offset} bytes")


if __name__ == "__main__":
    if sys.argv[1] == "--int8-rest":
        int8_rest(sys.argv[2], sys.argv[3])
    else:
        main(sys.argv[1], sys.argv[2])
