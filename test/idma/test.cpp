#include <iostream>
#include <string.h>
#include <cstdio>

#include "lisa.h"


// static pix_t xmImg[] = {
//     #include "xmImg.mhex"
// };

// static pix_t vmImg[] = {
//     #include "vmImg.mhex"
// };


int main() 
{
    printf("enable PLIC\n");
    enable_plic();
    // define idma parameters {Channel, Column, Row, Depth}
    shape<4> xm_fshp{32, 8, 4, 4}; 
    shape<4> xm_cshp{32, 4, 1, 1}; 
    shape<4> xm_pos{0, 0, 0, 0}; 

    shape<4> vm_fshp{32, 8, 4, 4}; 
    shape<4> vm_cshp{32, 4, 1, 1}; 
    shape<4> vm_pos{0, 0, 0, 0}; 
    uint64_t src_addr = xm_base;
    uint64_t vm_base = (uint64_t)get_slice_vm_base(); // Defined locally
    uint64_t dst_addr = vm_base;
    uint32_t src_size = get_shape_size(xm_fshp);

    // invoke tensor_copy
    // tensor_copy(xm_fshp, xm_cshp, xm_pos, src_addr, vm_fshp, vm_cshp, vm_pos, dst_addr);
    tensor_copy(xm_fshp, xm_cshp, xm_pos, src_addr, vm_fshp, 2);
    // test(1, 2, 3, 4, 5, 6);

    // // verify output
    // printf("Verifying Data...\n");
    // // tensor_t<pix_t,4,buffer_t> dtns = idma_inst->get_dst_tensor();
    // // tensor_iterator_t<pix_t,4> it(dtns);
    // pix_t *dst_ptr = (pix_t *)dst_addr;
    // int i = 0;
    // bool mismatch = false;
    // uint32_t total_elements = get_shape_size(vm_cshp);
    
    // for (i = 0; i < total_elements; i++) {
    //     pix_t act = dst_ptr[i];
    //     pix_t ref = vmImg[i]; 
        
    //     if (i < 16) { 
    //         printf("Index %d: VM=%d, XM=%d\n", i, (int)act, (int)ref);
    //         fflush(stdout);
    //     }
        
    //     if (act != ref) {
    //         mismatch = true;
    //         printf("Mismatch at %d: exp %d got %d\n", i, (int)ref, (int)act);
    //         fflush(stdout);
    //     }
    // }

    // if (!mismatch) {
    //     printf("Verification PASSED: VM data matches XM data.\n");
    //     fflush(stdout);
    // } else {
    //     printf("Verification FAILED.\n");
    //     fflush(stdout);
    // }

    // // exit
    // set_sim_finish_flag(0);
    return 0;
}