#pragma once

#include "npx_apis/tensor_api/tensor.hpp"

#include <stdint.h>

namespace lisa {

void tensor_copy(tensor::v200::shape<4> xm_fshp, tensor::v200::shape<4> xm_cshp,
                 tensor::v200::shape<4> xm_pos, uint64_t src_addr,
                 tensor::v200::shape<4> vm_fshp, tensor::v200::shape<4> vm_cshp,
                 tensor::v200::shape<4> vm_pos, uint64_t dst_addr);
}
