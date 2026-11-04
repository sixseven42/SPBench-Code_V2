"""Shared deterministic test data, without test collection dependencies."""

import numpy as np


def make_segy(
    path, values, *, endian="big", fmt=5, ffids=None, lines=None, dt=8000, extended=0, scalar=-10
):
    n, ns = values.shape
    binary = bytearray(400)

    def put(buf, offset, val, size=2, signed=False):
        buf[offset : offset + size] = int(val).to_bytes(size, endian, signed=signed)

    put(binary, 16, dt)
    put(binary, 20, ns)
    put(binary, 24, fmt)
    put(binary, 300, 256)
    put(binary, 304, extended)
    with open(path, "wb") as out:
        out.write(b" " * 3200)
        out.write(binary)
        out.write(b" " * (extended * 3200))
        for i, row in enumerate(values):
            header = bytearray(240)
            put(header, 8, ffids[i] if ffids is not None else i // 2, 4, True)
            put(header, 12, lines[i] if lines is not None else 1, 4, True)
            put(header, 0, n - i, 4, True)
            put(header, 70, scalar, 2, True)
            for offset in (72, 76, 80, 84):
                put(header, offset, 100 + i, 4, True)
            put(header, 88, 1)
            put(header, 114, ns)
            put(header, 116, dt)
            out.write(header)
            dtype = {1: "u4", 2: "i4", 3: "i2", 5: "f4", 8: "i1"}[fmt]
            out.write(row.astype(np.dtype((">" if endian == "big" else "<") + dtype)).tobytes())
