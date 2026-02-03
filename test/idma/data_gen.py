import numpy as np
import os
import sys

# ================= 配置区域 =================
FULL_SHAPE = (32, 8, 4, 1)  # (C, W, H, D)
SLICE_START = (0, 4, 0, 0)
SLICE_SIZE  = (32, 4, 1, 1)

FILE_FULL_TENSOR   = "input_tensor.bin"
FILE_GOLDEN_SLICE  = "golden_slice.bin"
FILE_OUTPUT_CHECK  = "output.bin"
# ===========================================

def save_tensor_f_order(tensor, filepath):
    """
    强制以 Fortran Order (Channel 优先) 保存 Tensor
    核心修正：使用 tensor.tobytes('F') 而不是 tofile()
    """
    with open(filepath, 'wb') as f:
        # tobytes('F') 会按照列优先提取字节流
        # 顺序: Dim 0 (C) 变化最快 -> Dim 1 -> Dim 2 -> Dim 3
        f.write(tensor.tobytes('F'))

def generate_mode():
    print("=" * 40)
    print("MODE 0: 生成")
    print("=" * 40)

    # 1. 生成随机数据
    tensor = np.random.randint(0, 256, size=FULL_SHAPE, dtype=np.uint8)
    
    # 2. 保存全量数据 (使用新函数)
    save_tensor_f_order(tensor, FILE_FULL_TENSOR)
    print(f"[保存] {FILE_FULL_TENSOR} OK")

    # 3. 执行切片
    sc, scol, srow, sd = SLICE_START
    lc, lcol, lrow, ld = SLICE_SIZE
    
    sliced_tensor = tensor[
        sc : sc + lc,
        scol : scol + lcol,
        srow : srow + lrow,
        sd : sd + ld
    ]

    # 4. 保存切片 (使用新函数)
    save_tensor_f_order(sliced_tensor, FILE_GOLDEN_SLICE)
    print(f"[保存] {FILE_GOLDEN_SLICE} OK")



def verify_mode():
    print("=" * 40)
    print("MODE 1: 验证")
    print("=" * 40)

    if not os.path.exists(FILE_GOLDEN_SLICE):
        print("请先运行 mode 0")
        return

    # 因为文件是 F-Order 存的，读取后必须 reshape(..., order='F') 才能还原逻辑坐标
    golden_bytes = np.fromfile(FILE_GOLDEN_SLICE, dtype=np.uint8)
    check_bytes  = np.fromfile(FILE_OUTPUT_CHECK, dtype=np.uint8)

    if golden_bytes.size != check_bytes.size:
        print("❌ 大小不一致")
        return

    if np.array_equal(golden_bytes, check_bytes):
        print("✅ 二进制流完全一致")
    else:
        print("❌ 内容不一致")
        diff_idx = np.where(golden_bytes != check_bytes)[0][0]
        print(f"  第一个不一致 Offset: {diff_idx}")
        print(f"  Golden: {golden_bytes[diff_idx]:02x}")
        print(f"  Output: {check_bytes[diff_idx]:02x}")
        assert False

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python data_gen.py 0")
    elif sys.argv[1] == '0':
        generate_mode()
    elif sys.argv[1] == '1':
        verify_mode()