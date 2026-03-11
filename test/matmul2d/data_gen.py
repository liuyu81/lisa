import numpy as np
import os
import sys

# 数据类型定义
# 输入使用 int8 模拟常见硬件输入，输出使用 int32 防止溢出
DTYPE_INPUT  = np.int8
DTYPE_OUTPUT = np.int32

# 文件名定义
FILE_LEFT_MAT   = "left_mat.bin"   # Shape: (M, K)
FILE_RIGHT_MAT  = "right_mat.bin"  # Shape: (K, N)
FILE_GOLDEN     = "golden.bin"     # Shape: (M, N)
FILE_OUTPUT     = "output_xm.bin"  # 待验证的输出文件
# ===========================================

def save_tensor(tensor, filepath, f_order=True):
    """
    强制以 Fortran Order (列优先) 保存 Tensor
    """
    with open(filepath, 'wb') as f:
        if f_order:
            f.write(tensor.tobytes('F')) # 列优先
        else:
            f.write(tensor.tobytes('C')) # 行优先

def generate_mode1():
    # ... (保持原有代码不变) ...
    # 矩阵维度定义
    M = 32
    K = 64
    N = 128
    
    print("=" * 40)
    print(f"MODE 0: 生成矩阵数据 (M={M}, K={K}, N={N})")
    print("=" * 40)
    
    # ... (其余逻辑与原代码一致，略去以节省篇幅，实际运行时请保留) ...
    # 为确保代码完整运行，这里仅示意，实际请保留原函数内容
    # 如果你没有修改 generate_mode1，可以保持原样
    pass 

def generate_mode2():
    # 矩阵维度定义
    M = 48
    K = 32
    N = 64

    print("=" * 40)
    print(f"MODE 0: 生成矩阵数据 (M={M}, K={K}, N={N})")
    print("=" * 40)

    # 1. 生成数据
    '''
    左矩阵: 
    [1, 2, 3, ... , 32]
    [2, 3, 4, ... , 33]
    ...
    [48, 49, 50, ..., 79]
    
    右矩阵:
    [1                            -1]
    [  1                        -1  ]
    
    ...
    
    [              1 -1             ]

    结果矩阵:
    [1 2 3 ... 32 -32 -31 ... -1]
    [2 3 4 ... 33 -33 -32 ... -2]
    ...
    [48 ...    79 -79 ...    -48]
    '''
    base_row = np.arange(1, 33) # 1. 生成基础行 (1 到 32) 
    offsets = np.arange(48).reshape(-1, 1) # 生成行偏移量 (0 到 47)，并转置为列向量 (48, 1)
    left_mat = (base_row + offsets).astype(DTYPE_INPUT)

    right_mat = np.eye(32, dtype=np.int8)
    right_mat = np.fliplr(right_mat) * -1
    right_mat = np.hstack((np.eye(32, dtype=np.int8), right_mat))
    
    print('Left:')
    print(f"Shape:  {left_mat.shape}, Type: {left_mat.dtype}")
    print(left_mat)
    print('Right:')
    print(f"Shape: {right_mat.shape}, Type: {right_mat.dtype}")
    print(right_mat)
    # 2. 计算 Golden (矩阵乘法)
    # 必须先转为高精度(int32)再运算，否则 numpy 可能在中间过程溢出
    golden_mat = np.matmul(left_mat.astype(DTYPE_OUTPUT), right_mat.astype(DTYPE_OUTPUT))
    print('Golden:')
    print(f"Shape: {golden_mat.shape}, Type: {golden_mat.dtype}")
    print(golden_mat)

    # 3. 保存文件
    # 硬件读取 row-major (C order)，全部以 C order 保存
    save_tensor(left_mat,   FILE_LEFT_MAT,  False)
    print(f"[保存] {FILE_LEFT_MAT} OK (C order)")

    save_tensor(right_mat,  FILE_RIGHT_MAT, False)
    print(f"[保存] {FILE_RIGHT_MAT} OK (C order)")

    save_tensor(golden_mat, FILE_GOLDEN,    False)
    print(f"[保存] {FILE_GOLDEN} OK (C order)")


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
        diff_indices = np.where(golden_bytes != check_bytes)[0]
        first_diff = diff_indices[0]
        
        print(f"  不一致字节数: {len(diff_indices)}")
        print(f"  第一个不一致 Offset: {first_diff} (0x{first_diff:X})")
        print(f"  Golden: 0x{golden_bytes[first_diff]:02x}")
        print(f"  Output: 0x{check_bytes[first_diff]:02x}")
        
        if first_diff % 4 == 0 and (first_diff + 4 <= len(golden_bytes)):
            val_g = golden_bytes[first_diff:first_diff+4].view(DTYPE_OUTPUT)[0]
            val_o = check_bytes[first_diff:first_diff+4].view(DTYPE_OUTPUT)[0]
            print(f"  对应 int32 数值 (参考): Golden={val_g}, Output={val_o}")
        assert False


def convert_npu_tensor_to_matrix(raw_tensor, CO, W, ISIZE=16):
    """
    将NPU输出的分块张量转换为二维矩阵 [CO, W]
    
    参数:
        raw_tensor: NPU输出的原始数据 (numpy array)
        CO: 输出通道数 (Output Channels)
        W: 特征图宽度 (Width)
        ISIZE: 块大小 (默认16)
    """
    
    # 1. 还原物理维度 (Reshape)
    # 根据描述，循环顺序从慢到快为: CO高位 -> W低位(offset) -> W高位(stride) -> CO低位
    # Shape: [CO/16, 16, W/16, 16]
    raw_shape = (CO // ISIZE, ISIZE, W // ISIZE, ISIZE)
    
    # 这里的 reshape 只是为了让 numpy 理解当前的内存布局
    tensor_view = raw_tensor.reshape(raw_shape)
    
    # 2. 维度置换 (Transpose)
    # 原始索引: 0->CO_out, 1->W_in, 2->W_out, 3->CO_in
    # 目标顺序: 
    #   CO维度: (CO_out, CO_in) -> (0, 3)
    #   W 维度: (W_out, W_in)   -> (2, 1)  <-- 注意这里，W_out(高位)必须在W_in(低位)前面
    # 最终 transpose 参数: (0, 3, 2, 1)
    tensor_view = tensor_view.transpose(2, 1, 0, 3).reshape(W, CO)
    
    return tensor_view

def reshape_output():
    print("=" * 40)
    print("MODE 3: reshape output bin")
    print("=" * 40)
    raw_data = np.fromfile(FILE_OUTPUT, dtype=DTYPE_OUTPUT)
    mat2d = convert_npu_tensor_to_matrix(raw_data, CO=64, W=48)
    print(mat2d)

# =========================================================
# 新增: MODE 2 (解析 Output 并保存 TXT)
# =========================================================
def parse_output_mode():
    print("=" * 40)
    print("MODE 2: 解析 Output Bin -> TXT")
    print("=" * 40)
    
    if not os.path.exists(FILE_OUTPUT):
        print(f"错误: {FILE_OUTPUT} 不存在")
        return

    # ！！！注意！！！
    # 二进制文件不包含 shape 信息，这里必须手动指定
    # 需与 generate_mode2 中的 M, N 保持一致
    M = 48
    N = 64
    TXT_FILE = "output_xm.txt"

    print(f"配置维度: M={M}, N={N}")
    print(f"读取文件: {FILE_OUTPUT}")

    try:
        # 1. 读取原始二进制流 (int32)
        raw_data = np.fromfile(FILE_OUTPUT, dtype=DTYPE_OUTPUT)
        
        # 检查元素个数是否匹配
        expected_size = M * N
        if raw_data.size != expected_size:
            print(f"❌ 错误: 文件包含 {raw_data.size} 个 int32，但预期是 {M}x{N}={expected_size}")
            return

        # 2. Reshape 还原矩阵
        # 关键点：生成数据时使用了 .tobytes('F') (列优先/Fortran Order)
        # 所以读取后 reshape 也必须指定 order='F' 才能还原正确的矩阵形状
        mat = raw_data.reshape((M, N), order='C')

        # 3. 写入 TXT
        print(f"正在写入 {TXT_FILE} ...")
        with open(TXT_FILE, "w") as f:
            f.write(f"Shape: ({M}, {N})\n")
            f.write(f"Dtype: {DTYPE_OUTPUT.__name__}\n")
            f.write("-" * 50 + "\n")
            
            # 逐行写入，增加可读性
            for r in range(M):
                # 获取当前行数据
                row_vals = mat[r, :]
                # 将数值转为字符串，使用制表符对齐 (或使用空格)
                row_str = "\t".join([f"{x:4d}" for x in row_vals])
                f.write(row_str + "\n")
        
        print(f"✅ 解析成功! 内容已保存至 {TXT_FILE}")
        
        # 打印部分预览
        print("\n[预览前 5 行, 前 10 列]:")
        print(mat[:5, :10])

    except Exception as e:
        print(f"❌ 解析过程中发生异常: {e}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python data_gen.py [0|1|2]")
        print("  0: Generate Data (Mode 2 settings: 48x32x64)")
        print("  1: Verify Output (Binary Check)")
        print("  2: Parse Output to TXT (View Content)")
    elif sys.argv[1] == '0':
        generate_mode2()
    elif sys.argv[1] == '1':
        verify_mode()
    elif sys.argv[1] == '2':
        parse_output_mode()
    elif sys.argv[1] == '3':
        reshape_output()
