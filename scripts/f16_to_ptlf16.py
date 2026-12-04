#!/usr/bin/env python3
"""Encode an F16 / BF16 / F32 GGUF model as a PTLF16 GGUF model."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gguf-py"))
import gguf  # noqa: E402

TRIBONACCI = 1.8392867552141612
RUNGS_PER_LN = 256.0 / math.log(TRIBONACCI)
BIAS = 16384
SIGN_BIT = 0x8000

FLOAT_TYPES = (
    gguf.GGMLQuantizationType.F16,
    gguf.GGMLQuantizationType.BF16,
    gguf.GGMLQuantizationType.F32,
)


def decode_bf16(data: np.ndarray, shape: np.ndarray) -> np.ndarray:
    u16 = np.frombuffer(data.tobytes(), dtype=np.uint16).reshape(tuple(reversed(shape)))
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def encode_ptlf16(arr: np.ndarray) -> np.ndarray:
    x = arr.astype(np.float64, copy=False)
    out = np.zeros(x.shape, dtype=np.uint16)
    nz = x != 0.0
    if np.any(nz):
        ax = np.abs(x[nz])
        r = np.rint(np.log(ax) * RUNGS_PER_LN).astype(np.int64) + BIAS
        r = np.clip(r, 1, 32767).astype(np.uint16)
        out[nz] = np.where(x[nz] < 0.0, np.uint16(SIGN_BIT) | r, r)
    return out


def convert(src: str, dst: str) -> None:
    reader = gguf.GGUFReader(src)
    arch = str(reader.fields["general.architecture"].parts[-1].tobytes(), "utf-8")
    writer = gguf.GGUFWriter(dst, arch=arch)
    for key, field in reader.fields.items():
        # the writer sets general.architecture itself
        if not key.startswith("GGUF.") and key != "general.architecture":
            writer.add_key_value(key, field.contents(), field.types[0])
    for t in reader.tensors:
        if t.tensor_type == gguf.GGMLQuantizationType.BF16:
            writer.add_tensor(t.name, encode_ptlf16(decode_bf16(t.data, t.shape)), raw_dtype=gguf.GGMLQuantizationType.PTLF16)
        elif t.tensor_type in FLOAT_TYPES:
            writer.add_tensor(t.name, encode_ptlf16(t.data), raw_dtype=gguf.GGMLQuantizationType.PTLF16)
        else:
            writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", help="input F16 / BF16 / F32 GGUF file")
    parser.add_argument("dst", help="output PTLF16 GGUF file")
    args = parser.parse_args()
    convert(args.src, args.dst)


if __name__ == "__main__":
    main()
