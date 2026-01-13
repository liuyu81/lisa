# lisa

Lihu Intrinsic System Architecture

## Build and Run
Build case
```bash
mkdir -p build && cd build && cmake .. && make <casename> (or make for all cases)
```

Run test case on prototype
```bash
GDB_CONFIG_YAML=<path/to/cfg.yaml> riscv64-huimt-elf-gdb -batch -x scripts/run.py <path/to/elf>
```