import numpy as np
import os
import sys

# ================= 配置区域 =================
# 矩阵维度定义
M = 1
K = 32
N = 64

# 数据类型定义
# 输入使用 int8 模拟常见硬件输入，输出使用 int32 防止溢出
DTYPE_INPUT  = np.int8
DTYPE_OUTPUT = np.int32

# 文件名定义
FILE_LEFT_MAT   = "left_mat.bin"   # Shape: (M, K)
FILE_RIGHT_MAT  = "right_mat.bin"  # Shape: (K, N)
FILE_GOLDEN     = "golden.bin"     # Shape: (M, N)
FILE_OUTPUT     = "output_xm.bin"     # 待验证的输出文件
# ===========================================

def save_tensor_f_order(tensor, filepath):
    """
    强制以 Fortran Order (列优先) 保存 Tensor
    """
    with open(filepath, 'wb') as f:
        # tobytes('F') 按照列优先提取字节流
        # 对于矩阵 (M, K)：先存第一列，再存第二列...
        f.write(tensor.tobytes('F'))

def generate_mode():
    print("=" * 40)
    print(f"MODE 0: 生成矩阵数据 (M={M}, K={K}, N={N})")
    print("=" * 40)

    # 1. 生成随机数据 (范围限制在 int8 可表示范围内)
    # left_mat: (M, K)
    # left_mat = np.random.randint(-10, 10, size=(M, K)).astype(DTYPE_INPUT)
    left_mat = np.arange(1, 33).reshape(1, 32).astype(DTYPE_INPUT)
    # right_mat: (K, N)
    # right_mat = np.random.randint(-10, 10, size=(K, N)).astype(DTYPE_INPUT)

    right_mat = np.eye(32, dtype=np.int8)
    right_mat = np.fliplr(right_mat) * -1
    right_mat = np.hstack((np.eye(32, dtype=np.int8), right_mat))
    
    print(f"Left Shape:  {left_mat.shape}, Type: {left_mat.dtype}")
    print(f"Right Shape: {right_mat.shape}, Type: {right_mat.dtype}")

    # 2. 计算 Golden (矩阵乘法)
    # 必须先转为高精度(int32)再运算，否则 numpy 可能在中间过程溢出
    golden_mat = np.matmul(left_mat.astype(DTYPE_OUTPUT), right_mat.astype(DTYPE_OUTPUT))
    
    print(f"Golden Shape: {golden_mat.shape}, Type: {golden_mat.dtype}")

    # 3. 保存文件 (使用 F-order)
    save_tensor_f_order(left_mat, FILE_LEFT_MAT)
    print(f"[保存] {FILE_LEFT_MAT} OK")

    save_tensor_f_order(right_mat, FILE_RIGHT_MAT)
    print(f"[保存] {FILE_RIGHT_MAT} OK")

    save_tensor_f_order(golden_mat, FILE_GOLDEN)
    print(f"[保存] {FILE_GOLDEN} OK")


def verify_mode():
    print("=" * 40)
    print("MODE 1: 验证 (Golden vs Output)")
    print("=" * 40)

    if not os.path.exists(FILE_GOLDEN):
        print(f"错误: {FILE_GOLDEN} 不存在，请先运行 mode 0")
        return

    if not os.path.exists(FILE_OUTPUT):
        print(f"错误: {FILE_OUTPUT} 不存在，请确保你的程序生成了此文件")
        return

    # 使用 uint8 读取以进行逐字节(Byte-level) 比较
    # 这样可以忽略 float/int32 的结构差异，纯粹比较二进制流
    golden_bytes = np.fromfile(FILE_GOLDEN, dtype=np.uint8)
    check_bytes  = np.fromfile(FILE_OUTPUT, dtype=np.uint8)

    print(f"Golden File Size: {golden_bytes.size} bytes")
    print(f"Output File Size: {check_bytes.size} bytes")

    if golden_bytes.size != check_bytes.size:
        print("❌ 错误：文件大小不一致")
        print(f"   Golden 期望: {golden_bytes.size}")
        print(f"   Output 实际: {check_bytes.size}")
        return

    if np.array_equal(golden_bytes, check_bytes):
        print("✅ 成功：二进制流完全一致")
    else:
        print("❌ 失败：内容不一致")
        # 找出第一个不同的字节位置
        diff_indices = np.where(golden_bytes != check_bytes)[0]
        first_diff = diff_indices[0]
        
        print(f"  不一致字节数: {len(diff_indices)}")
        print(f"  第一个不一致 Offset: {first_diff} (0x{first_diff:X})")
        print(f"  Golden: 0x{golden_bytes[first_diff]:02x}")
        print(f"  Output: 0x{check_bytes[first_diff]:02x}")
        
        # 尝试解释一下数值 (假设是 int32)
        if first_diff % 4 == 0 and (first_diff + 4 <= len(golden_bytes)):
            val_g = golden_bytes[first_diff:first_diff+4].view(DTYPE_OUTPUT)[0]
            val_o = check_bytes[first_diff:first_diff+4].view(DTYPE_OUTPUT)[0]
            print(f"  对应 int32 数值 (参考): Golden={val_g}, Output={val_o}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python matmul_gen.py [0|1]")
        print("  0: Generate Data")
        print("  1: Verify Output")
    elif sys.argv[1] == '0':
        generate_mode()
    elif sys.argv[1] == '1':
        verify_mode()