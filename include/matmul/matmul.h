#pragma once
#include "gemm.h"
#include <math.h>

using namespace tensor::v200;
using namespace npu;
#include <cstddef>
#include <cstdint>
#include <algorithm> // for std::swap

inline int get_target_index(int k) {
    int S = 16;
    // 1. 解析 k 到张量坐标 (co, ri, g, ci)
    // 张量布局: [N/ISIZE][S][M/S][ISIZE] -> [4][16][3][16]
    // 维度大小:
    //   Dim 0 (co): 4,  Stride: 16*3*16 = 768
    //   Dim 1 (ri): 16, Stride: 3*16 = 48
    //   Dim 2 (g) : 3,  Stride: 16
    //   Dim 3 (ci): 16, Stride: 1
    
    int co   = k / 768;
    int rem1 = k % 768;
    int ri   = rem1 / 48;
    int rem2 = rem1 % 48;
    int g    = rem2 / 16;
    int ci   = rem2 % 16;

    // 2. 映射回原始矩阵坐标 (r, c)
    // 逻辑：
    //   Group g, Row offset ri -> Original Row r
    //   Col Chunk co, Col offset ci -> Original Col c
    int r = g * S + ri;        // g*16 + ri
    int c = co * ISIZE + ci;   // co*16 + ci

    // 3. 计算原始矩阵线性下标
    // return r * N + c;
    return (r << 6) + c; // N=64, shift 6
}

// 核心重排函数：原地恢复矩阵
// 时间复杂度：O(TotalSize) - 每个元素搬运一次，检查环会有额外开销但常数很小
// 空间复杂度：O(1) - 不使用额外数组
void restore_matrix(acc_t* base, int M, int N) {
    int total_elements = M * N;

    for (int i = 0; i < total_elements; ++i) {
        // 1. 检查 i 是否是当前置换环的起点 (Cycle Leader)
        // 策略：沿着环走一圈，如果发现任何索引 j < i，则说明该环已处理过
        int curr = i;
        int next = get_target_index(curr);
        bool is_leader = true;

        while (next != i) {
            if (next < i) {
                is_leader = false;
                break;
            }
            curr = next;
            next = get_target_index(curr);
        }

        if (!is_leader) {
            continue; // 该元素已在之前的环处理中归位
        }

        // 2. 执行置换环 (Cycle Permutation)
        // 将手中的值 val 放入它应该去的位置 dest，并将 dest 处原本的值拿出来继续寻找下家
        acc_t val = base[i];
        curr = i;
        
        while (true) {
            int dest = get_target_index(curr);
            
            if (dest == i) {
                // 环结束，将最后持有的值填回起点
                base[i] = val;
                break;
            }

            // 交换：把 val 放入 base[dest]，同时让 val 持有 base[dest] 原本的值
            std::swap(val, base[dest]);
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
    restore_matrix(output_buffer.get_base(), (int)M, (int)N);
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