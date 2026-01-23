#include <cstdint>
#include <cstdio>
#include <string.h>

#include "lisa.h"

using namespace tensor::v200;
using namespace lisa;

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

  int ret = lisa::init_for_lut(gtoa_lut_gelu);

#if DEBUG

#endif

  printf("LUT operation %s!\n", ret == 0 ? "succeeded" : "failed");
  return 0;
}
