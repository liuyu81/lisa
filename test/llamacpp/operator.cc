#include <cstdint>
#include <cstdio>
#include <string.h>
#include "lisa.h"
#include "operator.h"
#include "llamacpp.h"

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

void npu_add_f32(NpuRpcData* rpc_request) {
  //printf("%s\n", __func__);
    
  if(rpc_request->arr_count != 2) {
    printf("%s: parameter count invalid\n", __func__);
    return;
  }

  uint32_t n = rpc_request->arr_lens[0];
  if(n != rpc_request->arr_lens[1]) {
    printf("%s: float array size not same\n", __func__);
    return;
  }

  float *out_f = (float *)malloc(n * sizeof(float));
  if(NULL == out_f) {
    printf("%s: out_f malloc fail\n", __func__);
    return;
  }

  fp_e5m10_t *in0 = reinterpret_cast<fp_e5m10_t *>(vm_base);
  fp_e5m10_t *in1 = reinterpret_cast<fp_e5m10_t *>(vm_base + n * sizeof(fp_e5m10_t));
  fp_e5m10_t *out = reinterpret_cast<fp_e5m10_t *>(vm_base + 2 * n * sizeof(fp_e5m10_t));

  for(uint32_t i = 0; i < n; i++){
    in0[i] = fp_e5m10_t(rpc_request->data_arrays[0][i]);
    in1[i] = fp_e5m10_t(rpc_request->data_arrays[1][i]);
    //printf("%s: out:%f, a:%f, b:%f\n", __func__, out[i], a, b);
  }

  enable_plic();
  auto tens_in1 = make_tensor<fp_e5m10_t>(in0, n * sizeof(fp_e5m10_t));
  auto tens_in2 = make_tensor<fp_e5m10_t>(in1, n * sizeof(fp_e5m10_t));
  auto tens_out = make_tensor<fp_e5m10_t>(out, n * sizeof(fp_e5m10_t));

  int ret = lisa::add<fp_e5m10_t>(tens_in1, tens_in2, tens_out);
  if(ret == 0) {
    /* for(uint32_t i = n-1; i > n-16; i--){
      printf("%s: a:%f, b:%f, out:%f\n", __func__, 
        static_cast<float>(in0[i]), 
        static_cast<float>(in1[i]),
        static_cast<float>(out[i]));
    } */

    for(uint32_t i = 0; i < n; i++){
      out_f[i] = static_cast<float>(out[i]);
    }

    rpc_data_send(out_f, rpc_request->func_name, n);
  } else {
    printf("%s: lisa add fail\n", __func__);
  }
}