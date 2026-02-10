/**
 * @file test.cpp
 * @brief Comprehensive ODMA (Output DMA) test
 *
 * Tests oDMA data transfer from on-chip VM to external memory (XM)
 * using the lisa::tensor_store() tensor-level API.
 *
 * ODMA is the reverse direction of IDMA:
 *   - IDMA: XM -> VM  (input DMA)   — lisa::tensor_copy()
 *   - ODMA: VM -> XM  (output DMA)  — lisa::tensor_store()
 *
 * Note: oDMA source AGU only accesses VM memory space. AM is not
 * directly accessible via oDMA; use CPU memcpy AM→VM first if needed.
 *
 * All test data and expected values are generated in-place. No external
 * data_gen.py or golden files are needed.
 *
 * === Test Cases ===
 *   1. VM -> XM: 1D basic (32 bytes, single column)
 *   2. VM -> XM: 2D multi-column with source offset
 *   3. VM -> XM: 3D tile (C × W × H)
 *   4. VM -> XM: 4D sub-tensor slicing
 *   5. VM -> XM: large channel count
 *   6. VM -> XM: non-zero destination position in XM
 *   7. VM -> XM: src and dst both with offset (双端偏移)
 *   8. VM -> XM: channel sub-range slicing
 *
 * Data layout: {Channel, Column(W), Row(H), Depth(D)}, Fortran order.
 */

#include <cstdint>
#include <cstdio>
#include <cstring>

#include "lisa.h"

using namespace tensor::v200;

// ============================================================
// Helpers
// ============================================================

/// Fill memory with an incrementing byte pattern.
static void fill_pattern(uint8_t *ptr, uint32_t size, uint8_t seed) {
  for (uint32_t i = 0; i < size; i++) {
    ptr[i] = (uint8_t)((seed + i) & 0xFF);
  }
}

/// Clear memory to a known sentinel so we can spot untouched bytes.
static void clear_mem(uint8_t *ptr, uint32_t size) {
  memset(ptr, 0xDE, size);
}

/// Compute flat index in Fortran (column-major) order for shape {C,W,H,D}.
static inline uint32_t flat_idx(int c, int w, int h, int d,
                                int C, int W, int H) {
  return (uint32_t)c + C * ((uint32_t)w + W * ((uint32_t)h + H * (uint32_t)d));
}

/// Verify that the src slice was correctly copied into the dst slice.
/// Returns number of mismatches (0 = pass).
static int verify(const char *name,
                  const uint8_t *src, shape<4> sf, shape<4> sp, shape<4> ss,
                  const uint8_t *dst, shape<4> df, shape<4> dp, shape<4> ds) {
  int errs = 0;
  for (int d = 0; d < ss[3]; d++) {
    for (int h = 0; h < ss[2]; h++) {
      for (int w = 0; w < ss[1]; w++) {
        for (int c = 0; c < ss[0]; c++) {
          uint32_t si = flat_idx(sp[0]+c, sp[1]+w, sp[2]+h, sp[3]+d,
                                 sf[0], sf[1], sf[2]);
          uint32_t di = flat_idx(dp[0]+c, dp[1]+w, dp[2]+h, dp[3]+d,
                                 df[0], df[1], df[2]);
          if (src[si] != dst[di]) {
            if (errs < 5) {
              printf("  [%s] MISMATCH [c%d,w%d,h%d,d%d] src=0x%02x dst=0x%02x\n",
                     name, c, w, h, d, src[si], dst[di]);
            }
            errs++;
          }
        }
      }
    }
  }
  uint32_t total = (uint32_t)ss[0] * ss[1] * ss[2] * ss[3];
  if (errs == 0)
    printf("[%s] PASS  (%u bytes)\n", name, total);
  else
    printf("[%s] FAIL  (%d / %u mismatches)\n", name, errs, total);
  return errs;
}

// ============================================================
// Test 1: VM -> XM 1D (32 bytes, one column)
// ============================================================
static int test_vm_xm_1d() {
  const char *N = "VM->XM 1D";
  shape<4> sf{32,1,1,1}, ss{32,1,1,1}, sp{0,0,0,0};
  shape<4> df{32,1,1,1}, ds{32,1,1,1}, dp{0,0,0,0};

  uint8_t *src = reinterpret_cast<uint8_t *>(vm_base);
  uint8_t *dst = reinterpret_cast<uint8_t *>(xm_base);

  fill_pattern(src, get_shape_size(sf), 0xA0);
  clear_mem(dst, get_shape_size(df));

  lisa::tensor_store(sf, ss, sp, vm_base, df, ds, dp, xm_base);
  return verify(N, src, sf, sp, ss, dst, df, dp, ds);
}

// ============================================================
// Test 2: VM -> XM 2D multi-column with source offset
// ============================================================
static int test_vm_xm_2d() {
  const char *N = "VM->XM 2D";
  shape<4> sf{16,8,1,1}, ss{16,4,1,1}, sp{0,2,0,0};
  shape<4> df{16,8,1,1}, ds{16,4,1,1}, dp{0,0,0,0};

  uint8_t *src = reinterpret_cast<uint8_t *>(vm_base);
  uint64_t  dst_addr = xm_base + 0x1000;
  uint8_t *dst = reinterpret_cast<uint8_t *>(dst_addr);

  fill_pattern(src, get_shape_size(sf), 0x10);
  clear_mem(dst, get_shape_size(df));

  lisa::tensor_store(sf, ss, sp, vm_base, df, ds, dp, dst_addr);
  return verify(N, src, sf, sp, ss, dst, df, dp, ds);
}

// ============================================================
// Test 3: VM -> XM 3D tile (C×W×H)
// ============================================================
static int test_vm_xm_3d() {
  const char *N = "VM->XM 3D";
  shape<4> sf{16,4,4,1}, ss{16,2,2,1}, sp{0,1,1,0};
  shape<4> df{16,4,4,1}, ds{16,2,2,1}, dp{0,0,0,0};

  uint8_t *src = reinterpret_cast<uint8_t *>(vm_base);
  uint64_t  dst_addr = xm_base + 0x2000;
  uint8_t *dst = reinterpret_cast<uint8_t *>(dst_addr);

  fill_pattern(src, get_shape_size(sf), 0x30);
  clear_mem(dst, get_shape_size(df));

  lisa::tensor_store(sf, ss, sp, vm_base, df, ds, dp, dst_addr);
  return verify(N, src, sf, sp, ss, dst, df, dp, ds);
}

// ============================================================
// Test 4: VM -> XM 4D sub-tensor slicing
// ============================================================
static int test_vm_xm_4d() {
  const char *N = "VM->XM 4D";
  shape<4> sf{32,8,4,4}, ss{32,4,2,2}, sp{0,2,1,1};
  shape<4> df{32,8,4,4}, ds{32,4,2,2}, dp{0,0,0,0};

  uint8_t *src = reinterpret_cast<uint8_t *>(vm_base);
  uint64_t  dst_addr = xm_base + 0x3000;
  uint8_t *dst = reinterpret_cast<uint8_t *>(dst_addr);

  fill_pattern(src, get_shape_size(sf), 0x50);
  clear_mem(dst, get_shape_size(df));

  lisa::tensor_store(sf, ss, sp, vm_base, df, ds, dp, dst_addr);
  return verify(N, src, sf, sp, ss, dst, df, dp, ds);
}

// ============================================================
// Test 5: VM -> XM large channel count
// ============================================================
static int test_vm_xm_large_ch() {
  const char *N = "VM->XM large-ch";
  shape<4> sf{128,4,2,1}, ss{128,4,2,1}, sp{0,0,0,0};
  shape<4> df{128,4,2,1}, ds{128,4,2,1}, dp{0,0,0,0};

  uint8_t *src = reinterpret_cast<uint8_t *>(vm_base);
  uint64_t  dst_addr = xm_base + 0x4000;
  uint8_t *dst = reinterpret_cast<uint8_t *>(dst_addr);

  fill_pattern(src, get_shape_size(sf), 0x77);
  clear_mem(dst, get_shape_size(df));

  lisa::tensor_store(sf, ss, sp, vm_base, df, ds, dp, dst_addr);
  return verify(N, src, sf, sp, ss, dst, df, dp, ds);
}

// ============================================================
// Test 6: VM -> XM with non-zero destination position
// ============================================================
static int test_vm_xm_dst_off() {
  const char *N = "VM->XM dst-off";
  shape<4> sf{16,4,2,1}, ss{16,2,1,1}, sp{0,1,0,0};
  shape<4> df{32,8,4,1}, ds{16,2,1,1}, dp{0,3,1,0};

  uint8_t *src = reinterpret_cast<uint8_t *>(vm_base);
  uint64_t  dst_addr = xm_base + 0x5000;
  uint8_t *dst = reinterpret_cast<uint8_t *>(dst_addr);

  fill_pattern(src, get_shape_size(sf), 0xBB);
  clear_mem(dst, get_shape_size(df));

  lisa::tensor_store(sf, ss, sp, vm_base, df, ds, dp, dst_addr);
  return verify(N, src, sf, sp, ss, dst, df, dp, ds);
}

// ============================================================
// Test 7: VM -> XM src and dst both with offset (双端偏移)
// ============================================================
static int test_vm_xm_dual_off() {
  const char *N = "VM->XM dual-off";
  // Source full {32,8,4,1}, copy {32,4,2,1} from pos {0,2,1,0}
  // Dest   full {32,8,4,1}, write to pos {0,4,2,0}
  shape<4> sf{32,8,4,1}, ss{32,4,2,1}, sp{0,2,1,0};
  shape<4> df{32,8,4,1}, ds{32,4,2,1}, dp{0,4,2,0};

  uint8_t *src = reinterpret_cast<uint8_t *>(vm_base);
  uint64_t  dst_addr = xm_base + 0x6000;
  uint8_t *dst = reinterpret_cast<uint8_t *>(dst_addr);

  fill_pattern(src, get_shape_size(sf), 0xCC);
  clear_mem(dst, get_shape_size(df));

  lisa::tensor_store(sf, ss, sp, vm_base, df, ds, dp, dst_addr);
  return verify(N, src, sf, sp, ss, dst, df, dp, ds);
}

// ============================================================
// Test 8: VM -> XM channel sub-range slicing
// ============================================================
static int test_vm_xm_ch_slice() {
  const char *N = "VM->XM ch-slice";
  // Full {64,4,2,1}, copy middle 32 channels: pos {16,0,0,0} size {32,4,2,1}
  shape<4> sf{64,4,2,1}, ss{32,4,2,1}, sp{16,0,0,0};
  shape<4> df{32,4,2,1}, ds{32,4,2,1}, dp{0,0,0,0};

  uint8_t *src = reinterpret_cast<uint8_t *>(vm_base);
  uint64_t  dst_addr = xm_base + 0x7000;
  uint8_t *dst = reinterpret_cast<uint8_t *>(dst_addr);

  fill_pattern(src, get_shape_size(sf), 0xDD);
  clear_mem(dst, get_shape_size(df));

  lisa::tensor_store(sf, ss, sp, vm_base, df, ds, dp, dst_addr);
  return verify(N, src, sf, sp, ss, dst, df, dp, ds);
}

// ============================================================
// Main
// ============================================================
int main() {
  printf("=== ODMA Test Suite ===\n");
  printf("  VM 0x%lx  XM 0x%lx  AM 0x%lx\n",
         (unsigned long)vm_base, (unsigned long)xm_base, (unsigned long)am_base);

  enable_plic();

  int fail = 0;

  printf("\n--- VM -> XM ---\n");
  fail += (test_vm_xm_1d()      != 0);
  fail += (test_vm_xm_2d()      != 0);
  fail += (test_vm_xm_3d()      != 0);
  fail += (test_vm_xm_4d()      != 0);
  fail += (test_vm_xm_large_ch()!= 0);
  fail += (test_vm_xm_dst_off() != 0);

  printf("\n--- VM -> XM (advanced) ---\n");
  fail += (test_vm_xm_dual_off() != 0);
  fail += (test_vm_xm_ch_slice() != 0);

  printf("\n=== Result: %d/8 passed ===\n", 8 - fail);
  return fail;
}
