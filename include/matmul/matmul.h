#pragma once
#include "gemm.h"


using namespace tensor::v200;
using namespace npu;
// 2D 矩阵乘法: [M, K] * [K, N] -> [M, N]
template<typename T, template<typename> class B>
void matmul_2d(const tensor_t<T, 2, B>& input, const tensor_t<T, 2, B>& weights, tensor_t<T, 2, B>& output){
    /*
       M: 图像的高度H
       K: 输入通道数Cin
       N: 输出通道数Cout
       batch和输入w都是1，卷积核1x1，输出w = 1，输出h = M
    */

    // // 首先提取出M，K，N
    // aoffset_t M = input.dims[0];
    // aoffset_t K = input.dims[1];
    // aoffset_t N = output.dims[1];
    // assert(K == output.dims[0]); // K必须相同
    // /* 创建conv2d对象，进行维度映射
    //   feature map: B = 1, W = 1, H = M, C = K
    //   weights: kernel_size = 1, stride = 1, dilation = 1, Cin = K, Cout = N */
    // aoffset_t Cin = K, Cout = N, W = 1, H = M, kernel_size = 1, stride = 1, dilation = 1;
    // Conv2d conv2d = Conv2d(Cin, Cout, {W, H}, kernel_size, stride, dilation, 0);
    // conv_rt cv = conv2d.gen_hlapi(input.ptr, weights.ptr, nullptr, output.ptr);
    // run_conv_hlapi(cv);
}

// 3D 矩阵乘法: [Batch, M, K] * [Batch, K, N] -> [Batch, M, N]
template<typename T, template<typename> class B>
void matmul_3d(const tensor_t<T, 3, B>& input, const tensor_t<T, 3, B>& weights, tensor_t<T, 3, B>& output){

}

// 4D 矩阵乘法: [B1, B2, M, K] * [B1, B2, K, N] -> [B1, B2, M, N]
template<typename T, template<typename> class B>
void matmul_4d(const tensor_t<T, 4, B>& input, const tensor_t<T, 4, B>& weights, tensor_t<T, 4, B>& output){

}