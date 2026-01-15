#include <cstdint>
#include <cstdio>
#include <string.h>

#include "lisa.h"

using namespace tensor::v200;

template <size_t R, template <typename> class B = buffer_t>
int compare_tensor(tensor_t<fp_e5m10_t, R, B> &tens1,
                   tensor_t<fp_e5m10_t, R, B> &tens2) {
  tensor_iterator_t<fp_e5m10_t, R, B> iter1(tens1);
  tensor_iterator_t<fp_e5m10_t, R, B> iter2(tens2);

  size_t i = 0;
  int ret = 0;
  do {
    fp_e5m10_t val1 = iter1.read();
    fp_e5m10_t val2 = iter2.read();

    if (val1.data != val2.data) {
      printf("Mis-matched at %d: %d != %d\n", i, val1.data, val2.data);
      ret = -2;
    }
    i++;
  } while (iter1.next() && iter2.next());
  return ret;
}

int main() {
#ifdef NPU_MEM_ECC
  uint32_t sfty_erp_ctrl_addr;
  sfty_erp_ctrl_addr = LOCAL_PERI_BASE + L1_SFTY_MMIO_OFFSET + 0x00000;
  vm_am_mem_init((uint32_t *)sfty_erp_ctrl_addr);
#endif

  printf("enable PLIC\n");
  enable_plic();

#ifdef RTL_ARC
  uint64_t xm_base = (uint64_t)0x1000000;
#else
  uint64_t xm_base = reinterpret_cast<uint64_t>(aligned_alloc(ONEMB, ONEMB));
#endif

  mem_alloc_t *xm = new mem_alloc_t(xm_base, 0x1000000);

  const int batch = 1;
  const int N = 128;
  const int channel = N;
  const int height = 1;
  const int width = 8;

  // BCHW input shape
  const shape<4> shp_in{batch, channel, height, width};
  const shape<4> shp_out{batch, channel, height, width};

  xbuffer_t<fp_e5m10_t> in1;
  xbuffer_t<fp_e5m10_t> in2;
  xbuffer_t<fp_e5m10_t> exp_out;

  xm->alloc(in1, get_shape_size(shp_in) * sizeof(fp_e5m10_t));
  xm->alloc(in2, get_shape_size(shp_in) * sizeof(fp_e5m10_t));
  xm->alloc(exp_out, get_shape_size(shp_out) * sizeof(fp_e5m10_t));

  // make test vector
  tensor_t<fp_e5m10_t, 4, xbuffer_t> tens_in1(in1, shp_in);
  tensor_t<fp_e5m10_t, 4, xbuffer_t> tens_in2(in2, shp_in);
  tensor_t<fp_e5m10_t, 4, xbuffer_t> tens_exp_out(exp_out, shp_out);

  tensor_init_fixed<fp_e5m10_t, 4, xbuffer_t>((fp_e5m10_t)1.0f, tens_in1);
  tensor_init_fixed<fp_e5m10_t, 4, xbuffer_t>((fp_e5m10_t)2.0f, tens_in2);
  tensor_init_fixed<fp_e5m10_t, 4, xbuffer_t>((fp_e5m10_t)3.0f, tens_exp_out);

  // print_tensor(tens_in);
  // print_tensor(tens_exp_out);

  xbuffer_t<fp_e5m10_t> buf_out;
  xm->alloc(buf_out, get_shape_size(shp_out) * sizeof(fp_e5m10_t));
  tensor_t<fp_e5m10_t, 4, xbuffer_t> tens_out(buf_out, shp_out);

  int ret = tensor_add_fp16(tens_in1, tens_in2, tens_out);
  // check output
  if (ret == 0) {
    // compare output
    ret = compare_tensor(tens_out, tens_exp_out);
  }
  printf("ret = %d\n", ret);
  set_sim_finish_flag(ret);
  return 0;
}
