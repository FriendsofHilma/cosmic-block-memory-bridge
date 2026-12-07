#!/usr/bin/env python3
"""Cosmic Block memory bridge for Python programs.

A small local system that lets a Python/neural-net program store and recall
"memories" using a Cosmic Block .cub file as the addressable 3D memory space.

Design (honest / minimal):
- The .cub file is the real Cosmic Block format (same header/layout as
  cosmic-block-c: 256-byte header, payload at 4096, one byte per cell, 0..9).
- The cube stores an activation/value code (0-9) at a deterministic 3D address.
- A sidecar JSONL file stores the actual memory payload (text, tags, metadata,
  timestamp, vector summary). The cube is the memory map; the JSONL is the note.
- No network, no external service, no hidden state.

This is not a neural network and not a claim that the Cosmic Block solves
memory. It is a practical bridge: deterministic addressing + inspectable cube.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import struct
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Iterable, Iterator

MAGIC = b"CBLCUBE\x00"
VERSION = 1
BYTE_ORDER = 0x01020304
HEADER_SIZE = 256
PAYLOAD_OFFSET = 4096
ALIGN = 4096
VALUE_MAX = 9
DEFAULTS = dict(planes=13, rows=13, cols=13, spaces=5, ho_count=2)

HEADER_STRUCT = struct.Struct("<8sIIIIIIIIIIQQQI180s")
# fields: magic,version,byte_order,planes,rows,cols,spaces,ho_count,flags,res0,res1,cell_bytes,payload_offset,payload_length,checksum,reserved180


def _align_up(value: int, alignment: int = ALIGN) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


def fnv1a(data: bytes) -> int:
    h = 2166136261
    for b in data:
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return h


@dataclass
class Geometry:
    planes: int = DEFAULTS["planes"]
    rows: int = DEFAULTS["rows"]
    cols: int = DEFAULTS["cols"]
    spaces: int = DEFAULTS["spaces"]
    ho_count: int = DEFAULTS["ho_count"]

    def validate(self) -> None:
        for name in ("planes", "rows", "cols", "spaces", "ho_count"):
            v = getattr(self, name)
            if not isinstance(v, int) or v <= 0:
                raise ValueError(f"invalid {name}: {v!r}")

    @property
    def cell_bytes(self) -> int:
        return self.planes * self.rows * self.cols

    @property
    def payload_length(self) -> int:
        return self.ho_count * self.spaces * self.cell_bytes

    @property
    def file_bytes(self) -> int:
        return _align_up(PAYLOAD_OFFSET + self.payload_length, ALIGN)


def _pack_header(g: Geometry, checksum: int = 0) -> bytes:
    reserved = b"\x00" * 180
    return HEADER_STRUCT.pack(
        MAGIC,
        VERSION,
        BYTE_ORDER,
        g.planes,
        g.rows,
        g.cols,
        g.spaces,
        g.ho_count,
        0,  # flags
        0,
        0,  # reserved0/1
        g.cell_bytes,
        PAYLOAD_OFFSET,
        g.payload_length,
        checksum,
        reserved,
    )


def header_checksum(g: Geometry) -> int:
    return fnv1a(_pack_header(g, checksum=0))


def build_header(g: Geometry) -> bytes:
    return _pack_header(g, checksum=header_checksum(g))


def parse_header(data: bytes) -> Geometry:
    if len(data) < HEADER_SIZE:
        raise ValueError("file too small for Cosmic Block header")
    fields = HEADER_STRUCT.unpack(data[:HEADER_SIZE])
    (magic, version, byte_order, planes, rows, cols, spaces, ho_count,
     _flags, _r0, _r1, cell_bytes, payload_offset, payload_length, checksum, _reserved) = fields
    if magic != MAGIC:
        raise ValueError("bad magic (not a CBLCUBE file)")
    if version != VERSION:
        raise ValueError(f"unsupported version: {version}")
    if byte_order != BYTE_ORDER:
        raise ValueError("byte-order marker mismatch")
    g = Geometry(planes, rows, cols, spaces, ho_count)
    g.validate()
    if cell_bytes != g.cell_bytes or payload_offset != PAYLOAD_OFFSET or payload_length != g.payload_length:
        raise ValueError("header geometry fields do not match")
    if checksum != header_checksum(g):
        raise ValueError("header checksum mismatch")
    return g


def cell_offset(g: Geometry, ho: int, space: int, z: int, y: int, x: int) -> int:
    for name, v, limit in [("ho", ho, g.ho_count), ("space", space, g.spaces), ("z", z, g.planes), ("y", y, g.rows), ("x", x, g.cols)]:
        if not (0 <= v < limit):
            raise IndexError(f"{name} out of range: {v} (limit {limit})")
    return PAYLOAD_OFFSET + ((ho * g.spaces + space) * g.planes * g.rows * g.cols + (z * g.rows + y) * g.cols + x)


def clamp_value(value: int) -> int:
    if not isinstance(value, int):
        raise TypeError(f"cell value must be int 0..9, got {type(value).__name__}")
    if not (0 <= value <= VALUE_MAX):
        raise ValueError(f"cell value out of range 0..9: {value}")
    return value


class CosmicMemory:
    def __init__(self, path: str | os.PathLike[str]):
        self.path = Path(path)
        self.sidecar = self.path.with_suffix(self.path.suffix + ".memory.jsonl")
        self.geometry = self._read_geometry()

    def _read_geometry(self) -> Geometry:
        with self.path.open("rb") as f:
            return parse_header(f.read(HEADER_SIZE))

    @classmethod
    def create(cls, path: str | os.PathLike[str], geometry: Geometry | None = None, overwrite: bool = False) -> "CosmicMemory":
        p = Path(path)
        g = geometry or Geometry()
        g.validate()
        if p.exists() and not overwrite:
            raise FileExistsError(f"file exists: {p}")
        data = bytearray(g.file_bytes)
        data[:HEADER_SIZE] = build_header(g)
        # payload is already zero-filled
        tmp = p.with_suffix(p.suffix + ".tmp")
        with tmp.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(p)
        return cls(p)

    def _read_byte(self, offset: int) -> int:
        with self.path.open("rb") as f:
            f.seek(offset)
            b = f.read(1)
            if len(b) != 1:
                raise IOError("unexpected EOF")
            return b[0]

    def _write_byte(self, offset: int, value: int) -> None:
        with self.path.open("r+b") as f:
            f.seek(offset)
            f.write(bytes([value]))

    def get_cell(self, ho: int, space: int, z: int, y: int, x: int) -> int:
        return self._read_byte(cell_offset(self.geometry, ho, space, z, y, x))

    def set_cell(self, ho: int, space: int, z: int, y: int, x: int, value: int) -> int:
        value = clamp_value(value)
        self._write_byte(cell_offset(self.geometry, ho, space, z, y, x), value)
        return value

    def address(self, key: str) -> dict[str, int]:
        """Deterministic 3D address for a key (stable across machines)."""
        digest = hashlib.sha256(key.encode("utf-8")).digest()
        n = int.from_bytes(digest[:8], "big")
        g = self.geometry
        # mix dimensions so nearby hashes don't all land in same line
        x = n % g.cols
        y = (n // g.cols) % g.rows
        z = (n // (g.cols * g.rows)) % g.planes
        space = (n // (g.cols * g.rows * g.planes)) % g.spaces
        ho = (n // (g.cols * g.rows * g.planes * g.spaces)) % g.ho_count
        return {"ho": int(ho), "space": int(space), "z": int(z), "y": int(y), "x": int(x)}

    def remember(self, key: str, value: int = 1, *, text: str | None = None, tags: list[str] | None = None, meta: dict[str, Any] | None = None) -> dict[str, Any]:
        """Store a memory: set cube cell value at key's address + append payload."""
        addr = self.address(key)
        value = self.set_cell(value=value, **addr)
        record = {
            "ts": dt.datetime.now(dt.timezone.utc).isoformat(),
            "key": key,
            "address": addr,
            "offset": cell_offset(self.geometry, **addr),
            "value": value,
            "text": text,
            "tags": tags or [],
            "meta": meta or {},
        }
        self.sidecar.parent.mkdir(parents=True, exist_ok=True)
        with self.sidecar.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def recall_exact(self, key: str) -> dict[str, Any]:
        """Read current cube value at key address + latest sidecar record for key."""
        addr = self.address(key)
        cell = self.get_cell(**addr)
        latest = None
        if self.sidecar.exists():
            for rec in self._iter_sidecar():
                if rec.get("key") == key:
                    latest = rec
        return {"key": key, "address": addr, "offset": cell_offset(self.geometry, **addr), "cell_value": cell, "latest": latest}

    def recall(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        """Simple local text search over sidecar payloads (no embedding model)."""
        q = query.lower().strip()
        if not q:
            return []
        out = []
        for rec in self._iter_sidecar():
            hay = " ".join([
                str(rec.get("key", "")),
                str(rec.get("text", "")),
                " ".join(rec.get("tags") or []),
                json.dumps(rec.get("meta") or {}, ensure_ascii=False),
            ]).lower()
            if q in hay:
                out.append(rec)
        # newest first
        out.reverse()
        return out[:max(0, limit)]

    def _iter_sidecar(self) -> Iterator[dict[str, Any]]:
        if not self.sidecar.exists():
            return
        with self.sidecar.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                if isinstance(obj, dict):
                    yield obj

    def stats(self) -> dict[str, Any]:
        g = self.geometry
        hist = [0] * 10
        total = 0
        nonzero = 0
        with self.path.open("rb") as f:
            f.seek(PAYLOAD_OFFSET)
            remaining = g.payload_length
            while remaining > 0:
                chunk = f.read(min(65536, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
                for b in chunk:
                    if b <= 9:
                        hist[b] += 1
                    total += 1
                    if b != 0:
                        nonzero += 1
        sidecar_lines = sum(1 for _ in self._iter_sidecar()) if self.sidecar.exists() else 0
        return {
            "path": str(self.path),
            "sidecar": str(self.sidecar),
            "geometry": asdict(g),
            "payload_bytes": g.payload_length,
            "file_bytes": g.file_bytes,
            "cells_total": total,
            "cells_nonzero": nonzero,
            "histogram_0_9": hist,
            "sidecar_records": sidecar_lines,
        }

    def encode_vector(self, key_prefix: str, vector: Iterable[float], *, space: int = 0, ho: int = 0, z: int = 0) -> dict[str, Any]:
        """Quantize a vector to 0..9 and store it along a line/plane in the cube.

        Useful as a simple bridge for neural-net embeddings. Not a learned codec.
        """
        vals = list(vector)
        if not vals:
            raise ValueError("vector is empty")
        lo, hi = min(vals), max(vals)
        span = (hi - lo) or 1.0
        g = self.geometry
        written = 0
        for i, v in enumerate(vals):
            y = (i // g.cols) % g.rows
            x = i % g.cols
            zz = (z + (i // (g.cols * g.rows))) % g.planes
            q = int(round((float(v) - lo) / span * VALUE_MAX))
            q = max(0, min(VALUE_MAX, q))
            self.set_cell(ho=ho, space=space, z=zz, y=y, x=x, value=q)
            written += 1
            if written >= g.planes * g.rows * g.cols:
                break
        rec = {
            "ts": dt.datetime.now(dt.timezone.utc).isoformat(),
            "key": key_prefix,
            "type": "vector",
            "address": {"ho": ho, "space": space, "z": z, "y": 0, "x": 0},
            "value": None,
            "text": None,
            "tags": ["vector", "quantized-0-9"],
            "meta": {"length": len(vals), "stored": written, "min": lo, "max": hi},
        }
        with self.sidecar.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec


def _cmd_init(args: argparse.Namespace) -> None:
    g = Geometry(args.planes, args.rows, args.cols, args.spaces, args.ho_count)
    mem = CosmicMemory.create(args.cube, g, overwrite=args.force)
    print(json.dumps({"ok": True, "created": str(mem.path), "geometry": asdict(g), "file_bytes": g.file_bytes}, ensure_ascii=False))


def _cmd_put(args: argparse.Namespace) -> None:
    mem = CosmicMemory(args.cube)
    rec = mem.remember(args.key, value=args.value, text=args.text, tags=args.tag or [], meta={})
    print(json.dumps(rec, ensure_ascii=False))


def _cmd_get(args: argparse.Namespace) -> None:
    mem = CosmicMemory(args.cube)
    print(json.dumps(mem.recall_exact(args.key), ensure_ascii=False))


def _cmd_recall(args: argparse.Namespace) -> None:
    mem = CosmicMemory(args.cube)
    print(json.dumps(mem.recall(args.query, limit=args.limit), ensure_ascii=False))


def _cmd_stats(args: argparse.Namespace) -> None:
    mem = CosmicMemory(args.cube)
    print(json.dumps(mem.stats(), ensure_ascii=False))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Cosmic Block memory bridge (local, stdlib-only).")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("init", help="Create a new .cub memory file")
    pi.add_argument("cube")
    pi.add_argument("--planes", type=int, default=DEFAULTS["planes"])
    pi.add_argument("--rows", type=int, default=DEFAULTS["rows"])
    pi.add_argument("--cols", type=int, default=DEFAULTS["cols"])
    pi.add_argument("--spaces", type=int, default=DEFAULTS["spaces"])
    pi.add_argument("--ho-count", type=int, default=DEFAULTS["ho_count"])
    pi.add_argument("--force", action="store_true")
    pi.set_defaults(func=_cmd_init)

    pp = sub.add_parser("put", help="Store a memory at deterministic cube address")
    pp.add_argument("cube")
    pp.add_argument("key")
    pp.add_argument("--value", type=int, default=1)
    pp.add_argument("--text")
    pp.add_argument("--tag", action="append")
    pp.set_defaults(func=_cmd_put)

    pg = sub.add_parser("get", help="Read cell + latest payload for key")
    pg.add_argument("cube")
    pg.add_argument("key")
    pg.set_defaults(func=_cmd_get)

    pr = sub.add_parser("recall", help="Search sidecar payloads")
    pr.add_argument("cube")
    pr.add_argument("query")
    pr.add_argument("--limit", type=int, default=10)
    pr.set_defaults(func=_cmd_recall)

    ps = sub.add_parser("stats", help="Show cube/sidecar stats")
    ps.add_argument("cube")
    ps.set_defaults(func=_cmd_stats)

    args = p.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
