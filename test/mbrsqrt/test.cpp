#include <cstdint>
#include <cstdio>
#include <string.h>

#include "lisa.h"

using namespace tensor::v200;
using namespace lisa;

template <typename T>
tensor_t<ixpix_t, 5, buffer_t> make_tensor(T *data, int N) {
  const int batch = 1;
  const int channel = N / 8 * sizeof(T) / sizeof(ixpix_t);
  const int height = 1;
  const int width = 8;
  const int depth = 1;
  const shape<5> shape{channel, 1, width, height, depth};
  buffer_t<ixpix_t> buf(reinterpret_cast<ixpix_t *>(data),
                        get_shape_size(shape));
  tensor_t<ixpix_t, 5, buffer_t> tensor(buf, shape);
  return tensor;
}
template <typename T>
tensor_t<ixpix_t, 1, buffer_t> make_tensor_p(T *data, int N) {
  const int bnum = 8;
  const shape<1> shape{bnum};
  buffer_t<ixpix_t> buf(reinterpret_cast<ixpix_t *>(data),
                        get_shape_size(shape));
  tensor_t<ixpix_t, 1, buffer_t> tensor(buf, shape);
  return tensor;
}

int main() {
  printf("enable PLIC\n");
  enable_plic();

  fp_e5m10_t *in0 = reinterpret_cast<fp_e5m10_t *>(vm_base);
  fp_e5m10_t *in1 = reinterpret_cast<fp_e5m10_t *>(vm_base + 0x200);
  fp_e8m23_t *scale = reinterpret_cast<fp_e8m23_t *>(vm_base + 0x1000);
  fp_e5m10_t *out = reinterpret_cast<fp_e5m10_t *>(vm_base + 0x600);


  auto tens_in1 = make_tensor<fp_e5m10_t>(in0, 128);
  auto tens_in2 = make_tensor<fp_e5m10_t>(in1, 128);
  auto tens_out = make_tensor<fp_e5m10_t>(out, 128);
  auto tens_scale = make_tensor_p<fp_e8m23_t>(scale, 128);
  for (int i = 0; i < 128; i++) {
    out[i]=(fp_e5m10_t)0.0f;
  }
// int ret = lisa::add<fp_e5m10_t>(tens_in1, tens_in2, tens_out);
  int ret = lisa::mbrsqrt<fp_e5m10_t>(tens_in1, tens_in2, tens_scale,tens_out);

// #if DEBUG
  for (int i = 0; i < 64; i++) {
    printf("in0[%d]=%f, in1[%d]=%f, scale[%d]=%f, out[%d]=%f\n", i, (float)in0[i], i,
           (float)in1[i], i, (float)scale[i], i,(float)out[i]);
  }
// #endif

  //printf("Add operation %s!\n", ret == 0 ? "succeeded" : "failed");
  return 0;
}
