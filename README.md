# lisa

Lihu Intrinsic System Architecture

## Build and Run
Build case
```bash
mkdir -p build && cd build && cmake .. && make <casename> (or make for all cases)
```
Create temporary test data
```bash
cd test/<testname> && python data_gen.py 0
```
Run test case on prototype(in repository root)
```bash
GDB_CONFIG_YAML=<path/to/cfg.yaml> riscv64-huimt-elf-gdb -batch -x scripts/run.py <path/to/elf>
```
Verify output
```bash
cd test/<testname> && python data_gen.py 1
```