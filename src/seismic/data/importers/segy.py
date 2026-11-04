"""Bounded, exact conventional SEG-Y decoding (rev0/rev1)."""

from pathlib import Path
import numpy as np

FORMATS = {1: (4, "u4"), 2: (4, "i4"), 3: (2, "i2"), 5: (4, "f4"), 8: (1, "i1")}


class SegySource:
    """Memory-mapped trace records; only requested gathers are decoded."""

    def __init__(self, path, endian="auto"):
        self.path = Path(path)
        with self.path.open("rb") as handle:
            header = handle.read(3600)
        if len(header) != 3600:
            raise ValueError(f"{path}: SEG-Y needs a complete 3600-byte header")
        candidates, reasons = [], []
        for order in ["big", "little"] if endian == "auto" else [endian]:
            try:
                candidates.append(self._layout(header[3200:], order))
            except ValueError as error:
                reasons.append(f"{order}: {error}")
        if len(candidates) != 1:
            if candidates:
                raise ValueError(f"{path}: ambiguous byte order; specify big or little explicitly")
            raise ValueError(f"{path}: unsupported or invalid SEG-Y: {'; '.join(reasons)}")
        self.endian, self.ns, self.format, self.start, self.count, self.dt = candidates[0]
        self.record_bytes = 240 + self.ns * FORMATS[self.format][0]
        self._bytes = np.memmap(self.path, mode="r", dtype="u1")
        self._prefix = ">" if self.endian == "big" else "<"
        try:
            ns = self.header({"byte": 115, "dtype": "uint16"})
            if np.any((ns != 0) & (ns != self.ns)):
                raise ValueError("Variable or conflicting trace sample counts are unsupported")
            dt = self.header({"byte": 117, "dtype": "uint16"})
            if self.dt and np.any((dt != 0) & (dt != self.dt)):
                raise ValueError("Trace sampling interval conflicts with the binary header")
        except BaseException:
            self.close()
            raise

    def _layout(self, header, endian):
        def integer(offset, length=2, signed=False):
            return int.from_bytes(header[offset : offset + length], endian, signed=signed)

        revision = integer(300)
        if revision not in (0, 256):
            raise ValueError(f"revision {revision:#x} unsupported; use conventional rev0/rev1")
        ns, fmt, dt = integer(20), integer(24), integer(16)
        if ns < 1 or fmt not in FORMATS:
            raise ValueError(
                f"unsupported samples/format ({ns}/{fmt}); supported codes are 1,2,3,5,8"
            )
        extended = integer(304, signed=True)
        if extended < 0:
            raise ValueError("Unknown extended text header count is unsupported")
        start = 3600 + extended * 3200
        size = self.path.stat().st_size - start
        record = 240 + ns * FORMATS[fmt][0]
        if size <= 0 or size % record:
            raise ValueError("File size does not match fixed-length conventional trace records")
        return endian, ns, fmt, start, size // record, dt

    def header(self, definition):
        dtype = np.dtype(self._prefix + np.dtype(definition["dtype"]).str[1:])
        offset = definition["byte"] - 1
        if offset < 0 or offset + dtype.itemsize > 240:
            raise ValueError("Header byte and dtype exceed the 240-byte trace header")
        return np.ndarray(
            (self.count,),
            dtype=dtype,
            buffer=self._bytes,
            offset=self.start + offset,
            strides=(self.record_bytes,),
        ).astype(dtype.newbyteorder("="), copy=True)

    def read(self, indices):
        dtype = np.dtype(self._prefix + FORMATS[self.format][1])
        values = np.ndarray(
            (self.count, self.ns),
            dtype=dtype,
            buffer=self._bytes,
            offset=self.start + 240,
            strides=(self.record_bytes, dtype.itemsize),
        )[indices]
        if self.format == 1:
            words = values.astype(np.uint32)
            sign = np.where(words >> 31, -1.0, 1.0)
            exponent = ((words >> 24) & 127).astype(np.int32) - 64
            # Powers of two and a 24-bit mantissa are exactly representable in
            # float64 throughout the IBM32 exponent range (including zero).
            return sign * np.ldexp((words & 0xFFFFFF).astype(np.float64), 4 * exponent - 24)
        return values.astype(dtype.newbyteorder("="), copy=False)

    def close(self):
        if hasattr(self, "_bytes"):
            self._bytes._mmap.close()
            del self._bytes
