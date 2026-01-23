#include <iostream>
#include <string.h>
#include <cstdio>

#include "lisa.h"


int main() 
{
    printf("enable PLIC\n");
    enable_plic();
    // define idma parameters {Channel, Column, Row, Depth}
    shape<4> xm_fshp{32, 8, 4, 4}; 
    shape<4> xm_cshp{32, 4, 1, 1}; 
    shape<4> xm_pos{0, 4, 0, 0}; 

    shape<4> vm_fshp{32, 8, 4, 4}; 
    shape<4> vm_cshp{32, 4, 1, 1}; 
    shape<4> vm_pos{0, 0, 0, 0}; 
    uint64_t src_addr = xm_base;
    uint64_t dst_addr = vm_base;
    uint32_t src_size = get_shape_size(xm_fshp);

    // invoke tensor_copy
    lisa::tensor_copy(xm_fshp, xm_cshp, xm_pos, src_addr, vm_fshp, vm_cshp, vm_pos, dst_addr);
}
