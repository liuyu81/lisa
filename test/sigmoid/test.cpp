#include <cstdint>
#include <cstdio>
#include <string.h>

#include "lisa.h"


using namespace tensor::v200;
using namespace lisa;
//#define DEBUG 1

template <typename T>
tensor_t<ixpix_t, 5, buffer_t> make_tensor(T *data, int N)
{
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

int main()
{
  printf("enable PLIC\n");
  enable_plic();

  fp_e5m10_t *in0 = reinterpret_cast<fp_e5m10_t *>(vm_base);
  fp_e5m10_t *out = reinterpret_cast<fp_e5m10_t *>(vm_base + 0x200);

  auto tens_in0 = make_tensor<fp_e5m10_t>(in0, 0x200);
  auto tens_out = make_tensor<fp_e5m10_t>(out, 0x200);

  int ret0 = lisa::init_for_lut(gtoa_lut_sigmoid);
  int ret = lisa::look_table<fp_e5m10_t>(tens_in0, tens_out);

#if DEBUG
  for (int i = 0; i < 128; i++)
  {
    printf("in0[%d]=%f, out[%d]=%f\n", i, (float)in0[i], i, (float)out[i]);
  }
#endif
  printf("LUT_INIToperation %s!\n", ret0 == 0 ? "succeeded" : "failed");
  printf("LUT_GELU operation %s!\n", ret == 0 ? "succeeded" : "failed");
  return 0;
}
