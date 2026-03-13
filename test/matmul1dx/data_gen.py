import numpy as np
import os
import sys

DTYPE_INPUT  = np.int8
DTYPE_OUTPUT = np.int32

FILE_VEC       = "vec.bin"        # Shape: (K,)
FILE_RIGHT_MAT = "right_mat.bin"  # Shape: (K, M) = left_mat^T
FILE_GOLDEN    = "golden.bin"     # Shape: (M,)
FILE_OUTPUT    = "output_vm.bin"  # 待验证的输出文件


def save_tensor(tensor, filepath):
    """以 C order (行优先) 保存 tensor"""
    with open(filepath, 'wb') as f:
        f.write(tensor.tobytes('C'))


def generate():
    M = 64
    K = 32

    print("=" * 40)
    print(f"MODE 0: 生成随机数据 (M={M}, K={K})")
    print("=" * 40)

    # 随机 int8，范围 [-16, 16) 避免 int32 累加溢出
    rng = np.random.default_rng()
    left_mat  = rng.integers(-16, 16, size=(M, K), dtype=DTYPE_INPUT)
    vec       = rng.integers(-16, 16, size=(K,),   dtype=DTYPE_INPUT)
    right_mat = left_mat.transpose().copy()  # [K, M]

    # Golden: 矩阵 × 向量，升精度后计算
    golden = left_mat.astype(DTYPE_OUTPUT) @ vec.astype(DTYPE_OUTPUT)

    print(f"left_mat: shape={left_mat.shape}, dtype={left_mat.dtype}")
    print(f"vec:      shape={vec.shape}, dtype={vec.dtype}")
    print(f"right_mat(shape=left_mat^T): shape={right_mat.shape}, dtype={right_mat.dtype}")
    print(f"golden:   shape={golden.shape}, dtype={golden.dtype}")

    save_tensor(vec, FILE_VEC)
    print(f"[保存] {FILE_VEC} OK")

    save_tensor(right_mat, FILE_RIGHT_MAT)
    print(f"[保存] {FILE_RIGHT_MAT} OK")

    save_tensor(golden, FILE_GOLDEN)
    print(f"[保存] {FILE_GOLDEN} OK")


def verify():
    print("=" * 40)
    print("MODE 1: 验证 (Golden vs Output)")
    print("=" * 40)

    if not os.path.exists(FILE_GOLDEN):
        print(f"错误: {FILE_GOLDEN} 不存在，请先运行 mode 0")
        return

    if not os.path.exists(FILE_OUTPUT):
        print(f"错误: {FILE_OUTPUT} 不存在，请确保程序已运行")
        return

    golden_bytes = np.fromfile(FILE_GOLDEN, dtype=np.uint8)
    check_bytes  = np.fromfile(FILE_OUTPUT, dtype=np.uint8)

    print(f"Golden File Size: {golden_bytes.size} bytes")
    print(f"Output File Size: {check_bytes.size} bytes")

    if golden_bytes.size != check_bytes.size:
        print("❌ 错误：文件大小不一致")
        print(f"   Golden 期望: {golden_bytes.size}")
        print(f"   Output 实际: {check_bytes.size}")
        assert False, "size mismatch"

    if np.array_equal(golden_bytes, check_bytes):
        print("✅ 成功：二进制流完全一致")
    else:
        print("❌ 失败：内容不一致")
        diff_indices = np.where(golden_bytes != check_bytes)[0]
        first_diff = diff_indices[0]
        print(f"  不一致字节数: {len(diff_indices)}")
        print(f"  第一个不一致 Offset: {first_diff} (0x{first_diff:X})")
        print(f"  Golden: 0x{golden_bytes[first_diff]:02x}")
        print(f"  Output: 0x{check_bytes[first_diff]:02x}")
        if first_diff % 4 == 0 and (first_diff + 4 <= len(golden_bytes)):
            val_g = golden_bytes[first_diff:first_diff+4].view(DTYPE_OUTPUT)[0]
            val_o = check_bytes[first_diff:first_diff+4].view(DTYPE_OUTPUT)[0]
            print(f"  对应 int32: Golden={val_g}, Output={val_o}")
        assert False


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python data_gen.py [0|1]")
        print("  0: Generate random data")
        print("  1: Verify output against golden")
    elif sys.argv[1] == '0':
        generate()
    elif sys.argv[1] == '1':
        verify()
