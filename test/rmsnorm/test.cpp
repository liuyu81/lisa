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
tensor_t<ixpix_t, 5, buffer_t> make_tensor(T *data ,bool flag) {
  const int batch = 1;
  const int channel = sizeof(T) / sizeof(int8_t);
  const int height = flag ? 8 : 1;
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
  const shape<1> shape{bnum*N};
  buffer_t<ixpix_t> buf(reinterpret_cast<ixpix_t *>(data),
                        get_shape_size(shape));
  tensor_t<ixpix_t, 1, buffer_t> tensor(buf, shape);
  return tensor;
}

int main() {
  printf("enable PLIC\n");
  enable_plic();

  fp_e5m10_t *in0 = reinterpret_cast<fp_e5m10_t *>(vm_base);
  fp_e5m10_t *out = reinterpret_cast<fp_e5m10_t *>(vm_base + 0x2000);
  fp_e5m10_t *in1 = reinterpret_cast<fp_e5m10_t *>(vm_base + 0x2000);
  fp_e5m10_t *out1 = reinterpret_cast<fp_e5m10_t *>(vm_base + 0x6000);
  fp_e5m10_t *out2 = reinterpret_cast<fp_e5m10_t *>(vm_base + 0x8000);
  fp_e8m23_t *scale = reinterpret_cast<fp_e8m23_t *>(vm_base + 0xA0000);


  auto tens_in1 = make_tensor<fp_e5m10_t>(in0, 1024);
  auto tens_out = make_tensor<fp_e5m10_t>(out, 128);
  auto tens_in2 = make_tensor<fp_e5m10_t>(in1, true);
  auto tens_out1 = make_tensor<fp_e5m10_t>(out1, false);
  auto tens_out2 = make_tensor<fp_e5m10_t>(out2, 1024);
  auto tens_scale = make_tensor_p<fp_e8m23_t>(scale, 1024/128);
  for (int i = 0; i < 1024; i++) {
    out2[i]=(fp_e5m10_t)0.0f;
  }

  int ret = lisa::cmse<fp_e5m10_t>(tens_in1, tens_out);
  
  for (int i = 0; i < 8; i++) {
    for(int j=0;j<16;j++)
      in1[i*128+j]=out[i*16];
  }
  //tens_in2 = tens_out.transpose({1, 2, 3, 0, 4});  
  ret = lisa::ereduce<fp_e5m10_t>(tens_in2, tens_out1);  

  ret = lisa::mbrsqrt<fp_e5m10_t>(tens_in1, tens_out1, tens_scale,tens_out2);

// #if DEBUG
  for (int i = 0; i < 64; i++) {
    printf("in0[%d]=%f, out[%d]=%f, in1[%d]=%f, out2[%d]=%f\n", i, (float)in0[i], i,
           (float)out[i], i, (float)out1[i], i,(float)out2[i]);
  }
  // for (int i = 0; i < 128; i++) {
  //   printf("out2[%d]=%f\n", i,(float)out2[i]);
  // }
// #endif

  printf("Add operation %s!\n", ret == 0 ? "succeeded" : "failed");
  return 0;
}
