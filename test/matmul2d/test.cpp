#include "lisa.h"


int main() {
    printf("enable PLIC\n");
    enable_plic();
    /* 准备encode_weights用到的参数 
    src_weights: 0x0到0x2000 8192个int8
    dst_weights: 0x2000到0x4000 8192个int8
    卷积参数：
        输入fm: b,w,h,c = [1, 1, 32, 64]
        卷积核: NI,NO,w,h = [64, 128, 1, 1] fshp: w, h, d = [1, 1, 1]
        输出形状w, h, d = [32, 1, 1]
        步长sshp: w, h, d = [1, 1, 1]
        扩张dshp: w, h, d = [1, 1, 1]
        输入尺寸plim: [31, 0, 0]
    */

    // aoffset_t M = 32, K = 64, N = 128; // 32 64 128
    aoffset_t M = 48, K = 32, N = 64; // 48 32 64
    coef_t * src_weights = (coef_t *)xm_base;
    coef_t * dst_weights = (coef_t *)(xm_base + K * N);
    aoffset_t NI = K, NO = N;
    shape<3> oshp = {M, 1, 1};
    shape<3> fshp = {1, 1, 1};
    shape<3> sshp = {1, 1, 1};
    shape<3> dshp = {1, 1, 1};
    shape<3> plim = {M - 1, 0, 0};

    // encode_weights(src_weights, dst_weights, NI, NO, oshp, fshp, sshp, dshp, plim);

    uint64_t left_mat_vm_addr  = vm_base;
    uint64_t left_mat_size = M * K;
    uint64_t right_mat_vm_addr = vm_base + left_mat_size;
    uint64_t right_mat_size = K * N;

    uint64_t output_am_addr = am_base;
    uint64_t output_size = M * N * sizeof(acc_t);
    uint64_t output_vm_addr = vm_base + left_mat_size + right_mat_size;
    printf("M = %d K = %d N = %d left_mat_size = %llu right_mat_size = %llu output_vm_addr = %llu\n", M, K, N, left_mat_size, right_mat_size, left_mat_size + right_mat_size);

    // left mat
    buffer_t<pix_t> left_vm_buffer((pix_t *)left_mat_vm_addr, left_mat_size);
    tensor_t<pix_t, 2, buffer_t> left_vm_tensor(left_vm_buffer, {K, M});

    // right mat
    buffer_t<coef_t> right_vm_buffer((coef_t *)right_mat_vm_addr, right_mat_size);
    tensor_t<coef_t, 2, buffer_t> right_vm_tensor(right_vm_buffer, {N, K});

    // output mat(am)
    buffer_t<acc_t> output_am_buffer((acc_t*)am_base, M * N * sizeof(acc_t));
 
    // output mat(vm)
    buffer_t<ixpix_t> output_vm_buffer((ixpix_t*)output_vm_addr, M * N * sizeof(acc_t));
    // tensor_t<ixpix_t, 5, buffer_t> out((ixpix_t*)output_buffer_vm, {ISIZE, CO / iszero});
    tensor_t<ixpix_t, 5, buffer_t> out(output_vm_buffer, shape<5>{1, 1, (aoffset_t)(M), 1, (aoffset_t)(N / ISIZE)}); // [D][H][W][Grp][C]

    // 2. 调用函数，拿到视图
    matmul_2d(left_vm_tensor, right_vm_tensor, output_am_buffer, dtype_int48, out); // [C][D][W][H][onn/msb/lsb][VSIZE] = VSIZE, 1, M / VSIZE, 1, 1, co

    return 0;
}