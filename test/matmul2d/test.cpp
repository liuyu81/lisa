#include "lisa.h"


int main() {
    printf("enable PLIC\n");
    enable_plic();

    // aoffset_t M = 32, K = 64, N = 128; // 32 64 128
    aoffset_t M = 48, K = 32, N = 64; // 48 32 64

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

    // left mat
    buffer_t<pix_t> left_buffer((pix_t *)left_mat_vm_addr, left_mat_size);
    tensor_t<pix_t, 2, buffer_t> left(left_buffer, {K, M});

    // right mat
    buffer_t<coef_t> right_buffer((coef_t *)right_mat_vm_addr, right_mat_size);
    tensor_t<coef_t, 2, buffer_t> right(right_buffer, {N, K});

    // output mat
    buffer_t<acc_t> output_buffer((acc_t*)am_base, M * N);

    // 2. 调用函数，拿到视图
    tensor_t<acc_t, 2, buffer_t> result = matmul_2d(left, right, output_buffer); // [C][D][W][H][onn/msb/lsb][VSIZE] = VSIZE, 1, M / VSIZE, 1, 1, co

    // tensor_iterator_t<ixacc_t, 6> otn(result);
    // do {
    //     ixacc_t real = otn.read();
    //     // choose valid w
    //     // aoffset_t w = otn.get_index(2) + otn.get_index(3) * VSIZE;
    //     printf("%d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d\n", (int)real[0], (int)real[1], (int)real[2], (int)real[3], (int)real[4], (int)real[5], (int)real[6], (int)real[7],
    //         (int)real[8], (int)real[9], (int)real[10], (int)real[11], (int)real[12], (int)real[13], (int)real[14], (int)real[15]);
    // } while (otn.next());

    void *output_xm_addr = (void *)(xm_base);
    serialize_tensor_to_memory(result, output_xm_addr);

    return 0;
}