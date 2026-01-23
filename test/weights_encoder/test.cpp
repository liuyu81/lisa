#include "lisa.h"
// #include "npx_apis/utils/npu_mem_map_define.hpp"
// #include "npx_apis/utils/npu_mem_utils.hpp"


int main(int argc, char const *argv[])
{
    enable_plic();
    printf("aaaaaaaaaaaaaaaa\n");
    // vm_am_mem_init((uint32_t *)L1_PERI_SFTY_MMIO_BASE);
    // printf("bbbbbbbbbbbbbbbb\n");
    
    /* 准备encode_weights用到的参数 
    src_weights: 0x0到0x800 2048个int8
    dst_weights: 0x800到0x1000 2048个int8
    xmalloc: 用于encode_weights内部分配内存，从dst_weights开始，全部xm都可用
    卷积参数：
        输入fm: b,w,h,c = [1, 1, 1, 32]
        卷积核: NI,NO,w,h = [32, 64, 1, 1] fshp: w, h, d = [1, 1, 1]
        输出形状w, h, d = [1, 1, 1]
        步长sshp: w, h, d = [1, 1, 1]
        扩张dshp: w, h, d = [1, 1, 1]
        输入尺寸plim: [1, 1, 0]
    */
    
    coef_t * src_weights = (coef_t *)xm_base;
    coef_t * dst_weights = (coef_t *)(xm_base + 0x800);
    mem_alloc_t *xmalloc  = new mem_alloc_t(xm_base + 0x1000, xm_size - 0x1000);
    aoffset_t NI = 32, NO = 64;
    shape<3> oshp = {1, 1, 1};
    shape<3> fshp = {1, 1, 1};
    shape<3> sshp = {1, 1, 1};
    shape<3> dshp = {1, 1, 1};
    shape<3> plim = {0, 0, 0};

    encode_weights(src_weights, dst_weights, xmalloc, NI, NO, oshp, fshp, sshp, dshp, plim);

    return 0;
}
