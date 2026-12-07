# Cosmic Block C interop

`cosmic_memory.py` uses the same `.cub` format as `cosmic-block-c`:

- magic `CBLCUBE\0`, version 1, byte-order `0x01020304`
- 256-byte header, payload offset 4096
- one byte per cell, value 0-9
- offset = 4096 + (ho*spaces + space)*planes*rows*cols + (z*rows + y)*cols + x

## Verified round-trip

With `cosmic-block-c/build/cosmic.exe` and this Python bridge:

```bash
# C creates/reads cube
cosmic.exe info demo/block.cube

# Python reads same cube
python cosmic_memory.py stats demo/block.cube

# Python writes a cell, C reads it
python -c "from cosmic_memory import CosmicMemory; m=CosmicMemory('demo.cub'); m.set_cell(0,0,6,7,8,9)"
cosmic.exe get demo.cub 0 0 6 7 8   # => 9

# C writes a cell, Python reads it
cosmic.exe set demo.cub 1 2 3 4 5 7
python -c "from cosmic_memory import CosmicMemory; m=CosmicMemory('demo.cub'); print(m.get_cell(1,2,3,4,5))"  # => 7
```

This means a Claude/neural-net Python program can use `CosmicMemory` as a memory
map while the C tool (`cosmic-block-c`) can inspect, verify, slice and debug the
same cube file.
