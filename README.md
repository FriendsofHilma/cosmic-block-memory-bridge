# Cosmic Block Memory Bridge

Small local Python system for using a Cosmic Block `.cub` file as an addressable memory space for a Python program / neural-network experiment.

## What it is

- Uses the **real Cosmic Block C format** (`CBLCUBE`, 256-byte header, payload at 4096, one byte per cell, values 0–9).
- Maps a key deterministically to a 3D cube address `(ho, space, z, y, x)` using SHA-256.
- Writes a 0–9 activation/value into that cube cell.
- Appends the actual memory payload (text/tags/meta/timestamp) to a sidecar JSONL file next to the cube: `<cube>.memory.jsonl`.

So the cube is the 3D memory map; the sidecar is the human/program-readable record.

## What it is not

- Not a trained neural network.
- Not semantic embedding search (recall is simple local text match over sidecar records).
- Not a claim that Cosmic Block solves AI memory.

## Usage (CLI)

```bash
# create a cube memory (default 13x13x13 x 5 spaces x 2 collections)
python tools/cosmic_memory.py init memory.cub

# store a memory
python tools/cosmic_memory.py put memory.cub "user:alice" --value 7 --text "Alice prefers short answers" --tag user --tag preference

# read exact key (cube cell + latest payload)
python tools/cosmic_memory.py get memory.cub "user:alice"

# search sidecar payloads
python tools/cosmic_memory.py recall memory.cub "alice"

# stats
python tools/cosmic_memory.py stats memory.cub
```

## Usage from Python

```python
from tools.cosmic_memory import CosmicMemory, Geometry

mem = CosmicMemory.create("memory.cub", Geometry())   # or CosmicMemory("memory.cub")
mem.remember("fact:sky", value=3, text="The sky was blue in the story.", tags=["fact"])
rec = mem.recall_exact("fact:sky")
hits = mem.recall("sky")

# Store a quantized vector (simple bridge for embeddings)
mem.encode_vector("embedding:doc1", [0.1, -0.2, 0.5, 1.2], space=0, ho=0, z=0)
```

## Files

- `memory.cub` — Cosmic Block cube file (C-compatible format)
- `memory.cub.memory.jsonl` — append-only memory payload records

## Compatibility

The `.cub` layout matches `cosmic-block-c/`:

- magic `CBLCUBE\0`
- version 1, byte-order marker `0x01020304`
- header 256 bytes, payload offset 4096
- one byte per cell, value 0–9
- offset = 4096 + (ho*spaces + space)*planes*rows*cols + (z*rows + y)*cols + x

You can inspect the same file with the C tools in `cosmic-block-c/`.
