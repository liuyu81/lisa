#include <cstdint>
#include <cstdio>
#include <string.h>

#include "lisa.h"

using namespace lisa;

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

  constexpr size_t N = 256;
  fp_e5m10_t *in1;
  fp_e5m10_t *in2;
  fp_e5m10_t *out;
  fp_e5m10_t *out_ref;

  xm->alloc(in1, N * sizeof(fp_e5m10_t));
  xm->alloc(in2, N * sizeof(fp_e5m10_t));
  xm->alloc(out, N * sizeof(fp_e5m10_t));
  xm->alloc(out_ref, N * sizeof(fp_e5m10_t));

  // initialize input data
  for (size_t i = 0; i < N; i++) {
    in1[i] = fp_e5m10_t(float(i) * 1.0f);
    in2[i] = fp_e5m10_t(float(i) * 2.0f);
    out_ref[i] = fp_e5m10_t(float(i) * 3.0f);
    out[i] = fp_e5m10_t(0.0f);
  }

  int ret = lisa::add(in1, in2, out, N);

  // compare results
  if (ret == 0) {
    for (int i = 0; i < N; i++) {
      if (out[i].data != out_ref[i].data) {
        printf("Mis-matched at %d: %d != %d\n", i, out[i].data,
               out_ref[i].data);
        ret = -2;
      }
    }
  }

  if (ret == 0) {
    printf("Add operation successful!\n");
  } else {
    printf("Add operation failed!\n");
  }
  return 0;
}
