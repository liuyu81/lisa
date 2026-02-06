#pragma once
#include "gemm.h"
#include <math.h>

using namespace tensor::v200;
using namespace npu;
#include <cstddef>
#include <cstdint>
#include <algorithm> // for std::swap

const int S = 16;

// 计算打乱后的线性索引 k 对应的原始矩阵线性索引
// Tensor Layout: [N/ISIZE][S][M/S][ISIZE] -> [4][16][3][16]
// Input: k (0 to 3071)
// Output: Target Index in MxN matrix (0 to 3071)
inline int get_target_index(int k, int N) {
    // 维度大小
    // Dim0 (ColChunk): 4
    // Dim1 (RowInGroup): 16
    // Dim2 (Group): 3
    // Dim3 (ColInChunk): 16
    
    // 1. 反解张量坐标
    // 步长计算:
    // Stride0 = 16 * 3 * 16 = 768
    // Stride1 = 3 * 16 = 48
    // Stride2 = 16
    // Stride3 = 1
    
    int co   = k / 768;
    int rem1 = k % 768;
    
    int ri   = rem1 / 48;
    int rem2 = rem1 % 48;
    
    int g    = rem2 / 16;
    int ci   = rem2 % 16;

    // 2. 映射回原始矩阵坐标 (r, c)
    // Group g 的起始行是 g*S
    // 当前行是起始行 + ri
    int r = g * S + ri;
    
    // ColChunk co 的起始列是 co*ISIZE
    // 当前列是起始列 + ci
    int c = co * ISIZE + ci;

    // 3. 返回线性坐标 (Row-Major)
    return r * N + c;
}

// 核心重排函数
void restore_matrix(void* base_ptr, int M, int N) {
    // 强制转换为 int32_t 指针，确保步长为 4 字节
    acc_t* base = (acc_t*)base_ptr;
    int total_elements = M * N;

    for (int i = 0; i < total_elements; ++i) {
        // Cycle Leader Detection (环起点检测)
        // 我们沿着置换环走，检查是否只有当前下标 i 是环中最小的。
        // 如果遇到任何 j < i，说明这个环之前已经处理过了，跳过。
        
        int curr = i;
        int next = get_target_index(curr, N);
        
        // 如果 next == i，说明元素就在它该在的位置（Self-loop），无需移动，直接继续
        if (next == i) {
            continue;
        }

        bool is_leader = true;
        
        // 检查环的前驱节点
        // 注意：这里为了效率，我们向前搜索。
        // 实际上只要顺着环走一圈，看有没有比 i 小的索引即可。
        int scan = next;
        while (scan != i) {
            if (scan < i) {
                is_leader = false;
                break;
            }
            scan = get_target_index(scan, N);
        }

        if (!is_leader) {
            continue;
        }

        // 执行置换环
        // 这里的逻辑是：把手里的值 val 放到它该去的地方 dest。
        // 然后拿起 dest 地方原来的值，继续找它该去的地方。
        acc_t val = base[i];
        curr = i;

        while (true) {
            int dest = get_target_index(curr, N);

            if (dest == i) {
                // 环闭合，把最后持有的值填回起点
                base[i] = val;
                break;
            }

            // 交换：把 val 放入 dest，并取出 dest 原有的值到 val
            std::swap(val, base[dest]);
            
            // 下一步处理刚刚取出的值
            curr = dest;
        }
    }
}

// 2D 矩阵乘法: [M, K] * [K, N] -> [M, N]
template<typename T, template<typename> class B>
tensor_t<acc_t, 2, B> matmul_2d(const tensor_t<T, 2, B>& left, const tensor_t<coef_t, 2, B>& right, B<acc_t>& output_buffer) {
    // 1. 维度提取
    aoffset_t K = left.dims[0];
    aoffset_t M = left.dims[1];
    aoffset_t N = right.dims[0];

    // 2. 输入处理 (不变) -> [Ci, 1, M, 1, 1] [ci][grp][W][H][D]
    aoffset_t Ci = K / ISIZE;
    B<ixpix_t> vec_left_buf(reinterpret_cast<ixpix_t*>(left.get_base()), left.get_buffer().get_size() / ISIZE);
    tensor_t<ixpix_t, 5, B> fm(vec_left_buf, {Ci, 1, M, 1, 1});

    // 3. 准备输出视图 (关键变化)
    // 这里的 output_buffer 是用户提供的原始内存。
    // 我们需要临时把它看作 ixacc_t (向量) 的 Buffer 传给硬件。
    
    // 硬件需要的维度: W=M (映射), Co=N/VSIZE
    aoffset_t co = N / ISIZE;
    aoffset_t m_div = M / VSIZE;
    
    // 强制转换 buffer 类型给 gemm 使用
    B<ixacc_t> vec_out_buf(
        reinterpret_cast<ixacc_t*>(output_buffer.get_base()), 
        output_buffer.get_size() / (sizeof(ixacc_t) / sizeof(acc_t))
    );

    // 6D 视图传给 Gemm: [VSIZE][onn/msb/lsb][H][W/VSIZE][D][co]
    tensor_t<ixacc_t, 6, B> hw_out(vec_out_buf, {VSIZE, 1, 1, m_div, 1, co});

    // 4. 执行计算 (直接写入用户的 output_buffer)
    // 物理写入顺序: 先写满一列 M (W维度)，再切到下一列 Co
    gemm(fm, right.get_buffer(), hw_out);

    // reorder_tensor_inplace(output_buffer.get_base(), (size_t)M, (size_t)N);
    // restore_matrix(output_buffer.get_base(), (int)M, (int)N);
    tensor_t<acc_t, 2, B> physical_tensor(output_buffer, {N, M});
    return physical_tensor;
}

// 3D 矩阵乘法: [Batch, M, K] * [Batch, K, N] -> [Batch, M, N]
template<typename T, template<typename> class B>
void matmul_3d(const tensor_t<T, 3, B>& input, const tensor_t<T, 3, B>& weights, tensor_t<T, 3, B>& output){

}

// 4D 矩阵乘法: [B1, B2, M, K] * [B1, B2, K, N] -> [B1, B2, M, N]
template<typename T, template<typename> class B>
void matmul_4d(const tensor_t<T, 4, B>& input, const tensor_t<T, 4, B>& weights, tensor_t<T, 4, B>& output){

}