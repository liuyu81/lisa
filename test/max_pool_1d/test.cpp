#include <cstdint>
#include <cstdio>

#include "lisa.h"

using namespace tensor::v200;
using namespace lisa;

// Create a 1D tensor: shape = {1 chn_vec, 1 grp, W, 1 height, 1 depth}
template <typename T>
tensor_t<ixpix_t, 5, buffer_t> make_tensor(T *data, int W) {
  const shape<5> shp{1, 1, (short)W, 1, 1};
  buffer_t<ixpix_t> buf(reinterpret_cast<ixpix_t *>(data), get_shape_size(shp));
  return tensor_t<ixpix_t, 5, buffer_t>(buf, shp);
}

int main() {
  printf("enable PLIC\n");
  enable_plic();

  // Input:  8 spatial positions x 16 channels (int8) = 128 bytes = 0x80
  // Output: 6 valid positions; hardware rounds up to TNSVSIZE alignment (max 8)
  //         allocate 8 positions x 16 channels = 128 bytes = 0x80 to be safe
  //   out_W = (in_W - kernel_W) / stride_W + 1 = (8 - 3) / 1 + 1 = 6
  int8_t *in  = reinterpret_cast<int8_t *>(vm_base);
  int8_t *out = reinterpret_cast<int8_t *>(vm_base + 0x80);

  auto tens_in  = make_tensor<int8_t>(in,  8); // input  width = 8
  auto tens_out = make_tensor<int8_t>(out, 6); // logical output width = 6 (hw may write up to 8)

  // 1D max pooling: kernel size=3, stride=1, no padding
  shape<2> kshp   = {3, 1}; // kernel  {W, H}
  shape<2> kstr   = {1, 1}; // stride  {W, H}

  int ret = lisa::max_pool_1d<int8_t>(tens_in, tens_out, kshp, kstr);

#if DEBUG
  for (int i = 0; i < 6 * 16; i++) {
    printf("out[%d]=%d\n", i, out[i]);
  }
#endif

  printf("MaxPool1D operation %s!\n", ret == 0 ? "succeeded" : "failed");
  return 0;
}
