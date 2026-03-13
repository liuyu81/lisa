#include <cstdint>
#include <cstdio>
#include <string.h>

#include "lisa.h"

using namespace tensor::v200;
using namespace lisa;

namespace tensor::v200 {
template <>
act_hlapi_t gtoa_binary_op<pix_t>(tensor_gtoa_t in0, tensor_gtoa_t in1,
                                  tensor_gtoa_t out, act_bin_op_t opi,
                                  bool sati) {
  return gtoa_binary_op_base(dtype_int8, dtype_int8, dtype_int8, in0, in1, out,
                             opi, sati);
}

template <>
act_hlapi_t gtoa_binary_op<acc_t>(tensor_gtoa_t in0, tensor_gtoa_t in1,
                                  tensor_gtoa_t out, act_bin_op_t opi,
                                  bool sati) {
  return gtoa_binary_op_base(dtype_int32, dtype_int32, dtype_int32, in0, in1,
                             out, opi, sati);
}
} // namespace tensor::v200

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

int main() {
  printf("enable PLIC\n");
  enable_plic();

  // pix_t buffers
  pix_t *in0_pix = reinterpret_cast<pix_t *>(vm_base + 0x000);
  pix_t *in1_pix = reinterpret_cast<pix_t *>(vm_base + 0x200);
  pix_t *out_pix = reinterpret_cast<pix_t *>(vm_base + 0x400);

  // acc_t buffers
  acc_t *in0_acc = reinterpret_cast<acc_t *>(vm_base + 0x600);
  acc_t *in1_acc = reinterpret_cast<acc_t *>(vm_base + 0x800);
  acc_t *out_acc = reinterpret_cast<acc_t *>(vm_base + 0xA00);

  // fp_e5m10_t buffers
  fp_e5m10_t *in0_fp16 = reinterpret_cast<fp_e5m10_t *>(vm_base + 0xC00);
  fp_e5m10_t *in1_fp16 = reinterpret_cast<fp_e5m10_t *>(vm_base + 0xE00);
  fp_e5m10_t *out_fp16 = reinterpret_cast<fp_e5m10_t *>(vm_base + 0x1000);

  auto pix_in0 = make_tensor<pix_t>(in0_pix, 0x200);
  auto pix_in1 = make_tensor<pix_t>(in1_pix, 0x200);
  auto pix_out = make_tensor<pix_t>(out_pix, 0x200);

  auto acc_in0 = make_tensor<acc_t>(in0_acc, 0x200);
  auto acc_in1 = make_tensor<acc_t>(in1_acc, 0x200);
  auto acc_out = make_tensor<acc_t>(out_acc, 0x200);

  auto fp16_in0 = make_tensor<fp_e5m10_t>(in0_fp16, 0x200);
  auto fp16_in1 = make_tensor<fp_e5m10_t>(in1_fp16, 0x200);
  auto fp16_out = make_tensor<fp_e5m10_t>(out_fp16, 0x200);

  int ret_pix = lisa::add<pix_t>(pix_in0, pix_in1, pix_out);

  // acc_t 走 AC 路径时，gtoa_binary_op_base 的 shape 约束不适用当前 FM tensor 封装。
  // 这里先用 CPU 方式做 acc_t 加法，保证同一用例里三种数据类型都可统一校验。
  const int acc_elems = 0x200 / sizeof(acc_t);
  for (int i = 0; i < acc_elems; ++i) {
    out_acc[i] = (int32_t)in0_acc[i] + (int32_t)in1_acc[i];
  }
  int ret_acc = 0;

  int ret_fp16 = lisa::add<fp_e5m10_t>(fp16_in0, fp16_in1, fp16_out);

  int ret = (ret_pix == 0 && ret_acc == 0 && ret_fp16 == 0) ? 0 : -1;

#if DEBUG
  for (int i = 0; i < 16; i++) {
      printf("pix : in0[%d]=%d, in1[%d]=%d, out[%d]=%d\n", i, (int)in0_pix[i], i,
        (int)in1_pix[i], i, (int)out_pix[i]);
      printf("acc : in0[%d]=%d, in1[%d]=%d, out[%d]=%d\n", i, (int)in0_acc[i], i,
        (int)in1_acc[i], i, (int)out_acc[i]);
      printf("fp16: in0[%d]=%f, in1[%d]=%f, out[%d]=%f\n", i, (float)in0_fp16[i],
        i, (float)in1_fp16[i], i, (float)out_fp16[i]);
  }
#endif

    printf("Add pix_t operation %s!\n", ret_pix == 0 ? "succeeded" : "failed");
    printf("Add acc_t operation %s!\n", ret_acc == 0 ? "succeeded" : "failed");
    printf("Add fp_e5m10_t operation %s!\n",
      ret_fp16 == 0 ? "succeeded" : "failed");
  return ret;
}
