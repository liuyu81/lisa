#pragma once
#include "gemm.h"
#include <math.h>

using namespace tensor::v200;
using namespace npu;
#include <cstddef>
#include <cstdint>
#include "gtoa_reorder/gtoa_reorder.h"

// 2D 矩阵乘法: [M, K] * [K, N] -> [M, N]
template<typename T, template<typename> class B>
void matmul_2d(const tensor_t<T, 2, B>& left, const tensor_t<coef_t, 2, B>& right, B<acc_t>& output_buffer,
    act_dtype_t outtp, tensor_t<ixpix_t, 5, buffer_t> out) {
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
    conv_rt conv_hlapi = gemm(fm, right.get_buffer(), hw_out);

    // reorder_tensor_inplace(output_buffer.get_base(), (size_t)M, (size_t)N);
    // restore_matrix(output_buffer.get_base(), (int)M, (int)N);
    tensor_t<acc_t, 2, B> physical_tensor(output_buffer, {N, M});
    GtoaReorder gtoa_inst(outtp, out);

    // [修改点]：传入对象引用
    run_hlapi_conv_gtoa(conv_hlapi, gtoa_inst, out);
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