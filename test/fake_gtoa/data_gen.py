import os
import sys
import numpy as np

DTYPE_INPUT = np.int8
DTYPE_ACC = np.int32
DTYPE_OUTPUT = np.int8

M = 48
K = 32
N = 64
SCALE = 32.0

FILE_LEFT = "left_mat.bin"
FILE_RIGHT = "right_mat.bin"
FILE_GOLDEN = "golden.bin"
FILE_OUTPUT = "output_vm.bin"


def save_tensor(tensor, filepath, order="C"):
    with open(filepath, "wb") as f:
        f.write(tensor.tobytes(order=order))


def quantize_per_tensor_s8(x, scale):
    # Keep rounding behavior consistent with C++ lroundf:
    # half away from zero (not bankers rounding).
    y = x.astype(np.float32) / np.float32(scale)
    q = np.where(y >= 0.0, np.floor(y + 0.5), np.ceil(y - 0.5)).astype(np.int32)
    q = np.clip(q, -128, 127).astype(DTYPE_OUTPUT)
    return q


def generate_mode():
    print("=" * 40)
    print(f"MODE 0: 生成测试数据 (M={M}, K={K}, N={N}, scale={SCALE})")
    print("=" * 40)

    rng = np.random.default_rng(20260313)
    left = rng.integers(-16, 16, size=(M, K), dtype=DTYPE_INPUT)
    right = rng.integers(-16, 16, size=(K, N), dtype=DTYPE_INPUT)

    acc = np.matmul(left.astype(DTYPE_ACC), right.astype(DTYPE_ACC))
    golden = quantize_per_tensor_s8(acc, SCALE)

    save_tensor(left, FILE_LEFT, order="C")
    save_tensor(right, FILE_RIGHT, order="C")
    save_tensor(golden, FILE_GOLDEN, order="C")

    print(f"[保存] {FILE_LEFT}")
    print(f"[保存] {FILE_RIGHT}")
    print(f"[保存] {FILE_GOLDEN}")


def verify_mode():
    print("=" * 40)
    print("MODE 1: 校验输出")
    print("=" * 40)

    if not os.path.exists(FILE_GOLDEN):
        print(f"错误: 缺少 {FILE_GOLDEN}，请先运行 mode 0")
        return

    if not os.path.exists(FILE_OUTPUT):
        print(f"错误: 缺少 {FILE_OUTPUT}")
        return

    golden = np.fromfile(FILE_GOLDEN, dtype=np.uint8)
    out = np.fromfile(FILE_OUTPUT, dtype=np.uint8)

    print(f"Golden size: {golden.size} bytes")
    print(f"Output size: {out.size} bytes")

    if golden.size != out.size:
        print("❌ 文件大小不一致")
        assert False

    if np.array_equal(golden, out):
        print("✅ 校验通过：二进制完全一致")
        return

    diff = np.where(golden != out)[0]
    first = int(diff[0])
    print("❌ 校验失败：内容不一致")
    print(f"不一致字节数: {len(diff)}")
    print(f"首个不一致 offset: {first} (0x{first:X})")
    print(f"golden: 0x{golden[first]:02x}")
    print(f"output: 0x{out[first]:02x}")
    assert False


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python data_gen.py [0|1]")
    elif sys.argv[1] == "0":
        generate_mode()
    elif sys.argv[1] == "1":
        verify_mode()
    else:
        print("Unknown mode, use 0 or 1")
