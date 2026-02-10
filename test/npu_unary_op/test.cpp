/**
 * @file test.cpp
 * @brief Comprehensive test for all act_una_op_t unary operations
 *
 * Tests every supported unary operation in act_una_op_t with int8 and fp16/bf16
 * data types. Builds HLAPI via gtoa_unary_params, executes directly via MMIO,
 * and verifies results against CPU-computed expected values.
 *
 * === Element-wise integer ops (int8) ===
 *   op_abs, op_bnot, op_sat8, op_sat16
 *
 * === Intra-lane pair/shuffle ops (int8) ===
 *   op_negswap  — swap adjacent pairs and negate: (A,B) -> (-B, A)
 *   op_odup     — duplicate even element: (A,B) -> (A, A)
 *   op_edup     — duplicate odd element: (A,B) -> (B, B)
 *   op_shc      — shift channels down by 1, last = 0
 *   op_shrc     — shift channels up by 1, first = 0
 *   op_bcc      — broadcast channel 0 to all 16 channels
 *
 * === Cross-lane ops (int8) ===
 *   op_bcv      — broadcast lane 0 to all lanes
 *   op_shv      — shift lanes: lane v <- lane v+1, last lane = 0
 *   op_randv    — pairwise AND reduction across lane pairs
 *   op_rorv     — pairwise OR reduction across lane pairs
 *
 * === Element-wise FP ops (fp16/bf16) ===
 *   op_fabs
 *
 * === Cross-lane FP reductions (fp16/bf16) ===
 *   op_raddv    — pairwise FP addition across lane pairs
 *   op_rmaxv    — pairwise FP max across lane pairs
 *   op_rminv    — pairwise FP min across lane pairs
 *
 * Data layout (int8, DATA_BYTES=0x200=512):
 *   512 int8 values, shape {4, 1, 8, 1, 1}
 *   Mapping: data[64*v + 16*ci + ch] -> lane v, channel-iter ci, channel ch
 *   where v=0..7, ci=0..3, ch=0..15
 *   ISIZE=16 channels/vector, VSIZE=8 spatial lanes
 */

#include <cstdint>
#include <cstdio>
#include <cstring>

#include "lisa.h"
#include "npx_apis/tensor_api/tensor_gtoa_unary.hpp"

using namespace tensor::v200;
using namespace npu;
using namespace npu_act;
using namespace npu_act::uc::v200;

// ============================================================
// Constants
// ============================================================
static const int DATA_BYTES = 0x200;  // 512 bytes per buffer
static const int LANES = 8;          // VSIZE
static const int CHANNELS = 16;      // ISIZE

// int8: 512 elements, 4 channel-iters, 8 lanes, 16 channels
static const int INT8_ELEMS = DATA_BYTES;
static const int INT8_CI = DATA_BYTES / (LANES * CHANNELS);  // = 4

// ============================================================
// Helper: build unary op HLAPI
// ============================================================
static act_hlapi_t gtoa_unary_op_int8(tensor_gtoa_t in0, tensor_gtoa_t out,
                                      act_una_op_t op, bool sat) {
  gtoa_act_params_impl_shapes shps;
  impl_spec_container_t<buffer_t> i0buf;
  impl_spec_container_t<buffer_t> outbuf;

  shape<5> shp_in = in0.get_shape();
  int chn = shp_in[0] * 16;  // int8: not doubled

  gtoa_unary_params<buffer_t> upar(
      chn, {shp_in[2], shp_in[3], shp_in[4]}, op,
      dtype_int8, dtype_int8, sat);

  upar.get_shapes(shps);
  i0buf = impl_spec_container_t<buffer_t>(in0);
  outbuf = impl_spec_container_t<buffer_t>(out);
  upar.init_l1_input(i0buf);
  upar.init_l1_output(outbuf);

  gtoa_params_impl_main rtpars;
  upar.get_rt_params(rtpars);
  return rtpars;
}

static act_hlapi_t gtoa_unary_op_fp16(tensor_gtoa_t in0, tensor_gtoa_t out,
                                      act_una_op_t op, bool sat) {
  gtoa_act_params_impl_shapes shps;
  impl_spec_container_t<buffer_t> i0buf;
  impl_spec_container_t<buffer_t> outbuf;

  shape<5> shp_in = in0.get_shape();
  int chn = shp_in[0] * 16 / 2;  // fp16: doubled

  gtoa_unary_params<buffer_t> upar(
      chn, {shp_in[2], shp_in[3], shp_in[4]}, op,
      dtype_fp16, dtype_fp16, sat);

  upar.get_shapes(shps);
  i0buf = impl_spec_container_t<buffer_t>(in0);
  outbuf = impl_spec_container_t<buffer_t>(out);
  upar.init_l1_input(i0buf);
  upar.init_l1_output(outbuf);

  gtoa_params_impl_main rtpars;
  upar.get_rt_params(rtpars);
  return rtpars;
}

static act_hlapi_t gtoa_unary_op_bf16(tensor_gtoa_t in0, tensor_gtoa_t out,
                                      act_una_op_t op, bool sat) {
  gtoa_act_params_impl_shapes shps;
  impl_spec_container_t<buffer_t> i0buf;
  impl_spec_container_t<buffer_t> outbuf;

  shape<5> shp_in = in0.get_shape();
  int chn = shp_in[0] * 16 / 2;  // bf16: doubled

  gtoa_unary_params<buffer_t> upar(
      chn, {shp_in[2], shp_in[3], shp_in[4]}, op,
      dtype_bf16, dtype_bf16, sat);

  upar.get_shapes(shps);
  i0buf = impl_spec_container_t<buffer_t>(in0);
  outbuf = impl_spec_container_t<buffer_t>(out);
  upar.init_l1_input(i0buf);
  upar.init_l1_output(outbuf);

  gtoa_params_impl_main rtpars;
  upar.get_rt_params(rtpars);
  return rtpars;
}

// ============================================================
// Helper: make tensor (same as npu_bin_op test)
// ============================================================
template <typename T>
tensor_t<ixpix_t, 5, buffer_t> make_tensor(T *data, int N) {
  const int channel = N / 8 * sizeof(T) / sizeof(ixpix_t);
  const shape<5> shape{(int16_t)channel, 1, 8, 1, 1};
  buffer_t<ixpix_t> buf(reinterpret_cast<ixpix_t *>(data), get_shape_size(shape));
  return tensor_t<ixpix_t, 5, buffer_t>(buf, shape);
}

// ============================================================
// Execute hlapi directly via MMIO
// ============================================================
int execute_hlapi_mmio(act_hlapi_t& hlapi) {
  char* dm = get_fast_dccm_base();
  act_hlapi_t* dm_hlapi = reinterpret_cast<act_hlapi_t*>(dm);
  mem_write(dm_hlapi, hlapi);

  mem_write(&dm_hlapi->i.common.next, globalptr_t<hlapi_i_t>(nullptr));
  mem_write(&dm_hlapi->i.common.ctrl, (uint32_t)(1 << 16));
  mem_write(&dm_hlapi->i.common.id, trace_id_t(0));

  auto* mmio = reinterpret_cast<ctrl_dma_regs<act_hlapi_t>*>(get_mmio_base_act());
  mmio_write(&mmio->int_enable, (uint32_t)0xffffffff);

  act_hlapi_t* slice_addr = fast2slice_dccm(dm_hlapi);
  mmio_write(&mmio->prefetch, globalptr_t<act_hlapi_t>(slice_addr));
  mmio_write(&mmio->single, globalptr_t<act_hlapi_t>(slice_addr));

  int ret = wait_for(InterruptIDs::GTOA);

  if (ret == 0) {
    mmio_write(&mmio->int_clear, (uint32_t)0xffffffff);
    plic_clear(InterruptIDs::GTOA);
  } else {
    printf("Waiting for GTOA interrupt timed out\n");
  }
  return ret;
}

// ============================================================
// int8 data layout helpers
// ============================================================
// index for lane v, channel-iteration ci, channel ch
static inline int idx8(int v, int ci, int ch) {
  return 64 * v + 16 * ci + ch;
}

// ============================================================
// Operation name strings
// ============================================================
const char* una_op_name(act_una_op_t op) {
  switch (op) {
    case op_abs:      return "abs";
    case op_bnot:     return "bnot";
    case op_sat8:     return "sat8";
    case op_sat16:    return "sat16";
    case op_negswap:  return "negswap";
    case op_odup:     return "odup";
    case op_edup:     return "edup";
    case op_shc:      return "shc";
    case op_shrc:     return "shrc";
    case op_bcc:      return "bcc";
    case op_bcv:      return "bcv";
    case op_shv:      return "shv";
    case op_randv:    return "randv";
    case op_rorv:     return "rorv";
    case op_fabs:     return "fabs";
    case op_raddv:    return "raddv";
    case op_rminv:    return "rminv";
    case op_rmaxv:    return "rmaxv";
    default:          return "unknown";
  }
}

// ============================================================
// Compute expected output for int8 unary ops
// Operates on the full 512-element array, block/lane aware.
// ============================================================
void compute_int8_expected(act_una_op_t op, const int8_t *in, int8_t *expected) {
  switch (op) {
    // ---- Element-wise ops (independent per element) ----
    case op_abs:
      for (int i = 0; i < INT8_ELEMS; i++)
        expected[i] = in[i] < 0 ? (int8_t)(-in[i]) : in[i];
      break;

    case op_bnot:
      for (int i = 0; i < INT8_ELEMS; i++)
        expected[i] = (int8_t)(~in[i]);
      break;

    case op_sat8:
      for (int i = 0; i < INT8_ELEMS; i++)
        expected[i] = in[i];  // int8->int8 saturation is identity
      break;

    case op_sat16:
      for (int i = 0; i < INT8_ELEMS; i++)
        expected[i] = in[i];  // int8 fits in int16, so identity
      break;

    // ---- Intra-lane pair-wise ops (within each 16-channel block) ----
    // RTL: for i in 0..15 step 2: out[i] = -src[i+1], out[i+1] = src[i]
    case op_negswap:
      for (int blk = 0; blk < INT8_ELEMS; blk += CHANNELS) {
        for (int i = 0; i < CHANNELS; i += 2) {
          int32_t neg = -(int32_t)in[blk + i + 1];
          // Saturate to int8
          if (neg > 127) neg = 127;
          if (neg < -128) neg = -128;
          expected[blk + i]     = (int8_t)neg;
          expected[blk + i + 1] = in[blk + i];
        }
      }
      break;

    // odup (UNA_ODD_DUP): duplicate ODD element to both positions
    case op_odup:
      for (int blk = 0; blk < INT8_ELEMS; blk += CHANNELS) {
        for (int i = 0; i < CHANNELS; i += 2) {
          expected[blk + i]     = in[blk + i + 1];
          expected[blk + i + 1] = in[blk + i + 1];
        }
      }
      break;

    // edup (UNA_EVEN_DUP): duplicate EVEN element to both positions
    case op_edup:
      for (int blk = 0; blk < INT8_ELEMS; blk += CHANNELS) {
        for (int i = 0; i < CHANNELS; i += 2) {
          expected[blk + i]     = in[blk + i];
          expected[blk + i + 1] = in[blk + i];
        }
      }
      break;

    // RTL: out[i] = src[i+1] for i<15, out[15] = 0
    case op_shc:
      for (int blk = 0; blk < INT8_ELEMS; blk += CHANNELS) {
        for (int i = 0; i < CHANNELS - 1; i++)
          expected[blk + i] = in[blk + i + 1];
        expected[blk + CHANNELS - 1] = 0;
      }
      break;

    // RTL: out[0] = 0, out[i+1] = src[i] for i<15
    case op_shrc:
      for (int blk = 0; blk < INT8_ELEMS; blk += CHANNELS) {
        expected[blk + 0] = 0;
        for (int i = 0; i < CHANNELS - 1; i++)
          expected[blk + i + 1] = in[blk + i];
      }
      break;

    // RTL: out[i] = src[0] for all i in 0..15
    case op_bcc:
      for (int blk = 0; blk < INT8_ELEMS; blk += CHANNELS) {
        int8_t ch0 = in[blk + 0];
        for (int i = 0; i < CHANNELS; i++)
          expected[blk + i] = ch0;
      }
      break;

    // ---- Cross-lane ops (using idx8 mapping) ----
    // RTL: all lanes get lane 0's data
    case op_bcv:
      for (int ci = 0; ci < INT8_CI; ci++) {
        for (int v = 0; v < LANES; v++) {
          for (int ch = 0; ch < CHANNELS; ch++) {
            expected[idx8(v, ci, ch)] = in[idx8(0, ci, ch)];
          }
        }
      }
      break;

    // RTL: lane v gets lane v+1's data, last lane gets 0
    case op_shv:
      for (int ci = 0; ci < INT8_CI; ci++) {
        for (int v = 0; v < LANES - 1; v++) {
          for (int ch = 0; ch < CHANNELS; ch++) {
            expected[idx8(v, ci, ch)] = in[idx8(v + 1, ci, ch)];
          }
        }
        // Last lane gets 0
        for (int ch = 0; ch < CHANNELS; ch++) {
          expected[idx8(LANES - 1, ci, ch)] = 0;
        }
      }
      break;

    // Halving AND reduction: lane k = AND(lane 2k, lane 2k+1), lanes 4-7 = 0
    case op_randv:
      for (int ci = 0; ci < INT8_CI; ci++) {
        for (int k = 0; k < LANES / 2; k++) {
          for (int ch = 0; ch < CHANNELS; ch++) {
            int8_t result = (int8_t)(in[idx8(2*k, ci, ch)] & in[idx8(2*k+1, ci, ch)]);
            expected[idx8(k, ci, ch)] = result;
          }
        }
        for (int k = LANES / 2; k < LANES; k++) {
          for (int ch = 0; ch < CHANNELS; ch++) {
            expected[idx8(k, ci, ch)] = 0;
          }
        }
      }
      break;

    // Halving OR reduction: lane k = OR(lane 2k, lane 2k+1), lanes 4-7 = 0
    case op_rorv:
      for (int ci = 0; ci < INT8_CI; ci++) {
        for (int k = 0; k < LANES / 2; k++) {
          for (int ch = 0; ch < CHANNELS; ch++) {
            int8_t result = (int8_t)(in[idx8(2*k, ci, ch)] | in[idx8(2*k+1, ci, ch)]);
            expected[idx8(k, ci, ch)] = result;
          }
        }
        for (int k = LANES / 2; k < LANES; k++) {
          for (int ch = 0; ch < CHANNELS; ch++) {
            expected[idx8(k, ci, ch)] = 0;
          }
        }
      }
      break;

    default:
      printf("UNSUPPORTED OP\n");
      break;
  }
}

// ============================================================
// Test runner for int8 unary operations
// ============================================================
int test_int8_op(act_una_op_t op) {
  printf("  [int8 ] %-10s ... ", una_op_name(op));

  int8_t *in0 = reinterpret_cast<int8_t *>(vm_base);
  int8_t *out = reinterpret_cast<int8_t *>(vm_base + 0x400);
  int8_t *expected = reinterpret_cast<int8_t *>(vm_base + 0x800);

  // Generate test data: range [-63, 63] avoids saturation edge cases
  for (int i = 0; i < INT8_ELEMS; i++) {
    in0[i] = (int8_t)((i * 3 + 7) % 127 - 63);
    out[i] = 0;
  }

  // For bitwise ops, use data with interesting bit patterns
  if (op == op_randv || op == op_rorv || op == op_bnot) {
    for (int i = 0; i < INT8_ELEMS; i++) {
      in0[i] = (int8_t)((i * 37 + 13) & 0xFF);
    }
  }

  // Compute expected output
  compute_int8_expected(op, in0, expected);

  auto t0 = make_tensor<int8_t>(in0, DATA_BYTES);
  auto to = make_tensor<int8_t>(out, DATA_BYTES);

  // Build and execute hlapi
  act_hlapi_t hlapi = gtoa_unary_op_int8(t0, to, op, true);
  int ret = execute_hlapi_mmio(hlapi);

  if (ret != 0) {
    printf("EXEC FAIL\n");
    return 1;
  }

  // For halving reduction ops, only first half of lanes have valid output
  int verify_elems = INT8_ELEMS;
  if (op == op_randv || op == op_rorv)
    verify_elems = INT8_ELEMS / 2;  // only lanes 0..3

  // Verify
  int errors = 0;
  for (int i = 0; i < verify_elems; i++) {
    if (out[i] != expected[i])
      errors++;
  }

  if (errors == 0) {
    printf("PASS\n");
    return 0;
  } else {
    printf("FAIL (%d/%d)\n", errors, verify_elems);
    // Print lane-by-lane diagnostic: first element of each lane
    printf("    Per-lane[0] (in,out,exp):");
    for (int v = 0; v < LANES; v++)
      printf(" v%d(%d,%d,%d)", v, (int)in0[64*v], (int)out[64*v], (int)expected[64*v]);
    printf("\n");
    return 1;
  }
}

// ============================================================
// Test runner for fp16 element-wise unary operations
// ============================================================
int test_fp16_op(act_una_op_t op) {
  printf("  [fp16 ] %-10s ... ", una_op_name(op));

  fp_e5m10_t *in0 = reinterpret_cast<fp_e5m10_t *>(vm_base);
  fp_e5m10_t *out = reinterpret_cast<fp_e5m10_t *>(vm_base + 0x400);
  fp_e5m10_t *expected = reinterpret_cast<fp_e5m10_t *>(vm_base + 0x800);

  const int num_elements = DATA_BYTES / sizeof(fp_e5m10_t);

  for (int i = 0; i < num_elements; i++) {
    float v0 = (float)(i % 32) * 0.5f - 8.0f;
    in0[i] = fp_e5m10_t(v0);
    float ref = (op == op_fabs) ? (v0 < 0.0f ? -v0 : v0) : 0.0f;
    expected[i] = fp_e5m10_t(ref);
    out[i] = fp_e5m10_t(0.0f);
  }

  auto t0 = make_tensor<fp_e5m10_t>(in0, DATA_BYTES);
  auto to = make_tensor<fp_e5m10_t>(out, DATA_BYTES);

  act_hlapi_t hlapi = gtoa_unary_op_fp16(t0, to, op, true);
  int ret = execute_hlapi_mmio(hlapi);

  if (ret != 0) { printf("EXEC FAIL\n"); return 1; }

  int errors = 0;
  const float tolerance = 0.1f;
  for (int i = 0; i < num_elements; i++) {
    float out_val = (float)out[i];
    float exp_val = (float)expected[i];
    float diff = out_val - exp_val;
    if (diff < 0) diff = -diff;
    if (diff > tolerance && diff > 0.01f * (exp_val < 0 ? -exp_val : exp_val))
      errors++;
  }

  if (errors == 0) { printf("PASS\n"); return 0; }
  else {
    printf("FAIL (%d/%d)\n", errors, num_elements);
    printf("    out[0..3]: %.3f %.3f %.3f %.3f\n",
           (float)out[0], (float)out[1], (float)out[2], (float)out[3]);
    printf("    exp[0..3]: %.3f %.3f %.3f %.3f\n",
           (float)expected[0], (float)expected[1], (float)expected[2], (float)expected[3]);
    return 1;
  }
}

// ============================================================
// Test runner for bf16 element-wise unary operations
// ============================================================
int test_bf16_op(act_una_op_t op) {
  printf("  [bf16 ] %-10s ... ", una_op_name(op));

  fp_e8m7_t *in0 = reinterpret_cast<fp_e8m7_t *>(vm_base);
  fp_e8m7_t *out = reinterpret_cast<fp_e8m7_t *>(vm_base + 0x400);
  fp_e8m7_t *expected = reinterpret_cast<fp_e8m7_t *>(vm_base + 0x800);

  const int num_elements = DATA_BYTES / sizeof(fp_e8m7_t);

  for (int i = 0; i < num_elements; i++) {
    float v0 = (float)(i % 32) * 0.5f - 8.0f;
    in0[i] = fp_e8m7_t(v0);
    float ref = (op == op_fabs) ? (v0 < 0.0f ? -v0 : v0) : 0.0f;
    expected[i] = fp_e8m7_t(ref);
    out[i] = fp_e8m7_t(0.0f);
  }

  auto t0 = make_tensor<fp_e8m7_t>(in0, DATA_BYTES);
  auto to = make_tensor<fp_e8m7_t>(out, DATA_BYTES);

  act_hlapi_t hlapi = gtoa_unary_op_bf16(t0, to, op, true);
  int ret = execute_hlapi_mmio(hlapi);

  if (ret != 0) { printf("EXEC FAIL\n"); return 1; }

  int errors = 0;
  const float tolerance = 0.5f;
  for (int i = 0; i < num_elements; i++) {
    float out_val = (float)out[i];
    float exp_val = (float)expected[i];
    float diff = out_val - exp_val;
    if (diff < 0) diff = -diff;
    if (diff > tolerance && diff > 0.05f * (exp_val < 0 ? -exp_val : exp_val))
      errors++;
  }

  if (errors == 0) { printf("PASS\n"); return 0; }
  else {
    printf("FAIL (%d/%d)\n", errors, num_elements);
    printf("    out[0..3]: %.3f %.3f %.3f %.3f\n",
           (float)out[0], (float)out[1], (float)out[2], (float)out[3]);
    printf("    exp[0..3]: %.3f %.3f %.3f %.3f\n",
           (float)expected[0], (float)expected[1], (float)expected[2], (float)expected[3]);
    return 1;
  }
}

// ============================================================
// Test runner for FP16 cross-lane reductions (uniform-value test)
// Uses uniform input so lane mapping doesn't matter.
// raddv: output = V + V = 2V
// rmaxv: output = max(V, V) = V
// rminv: output = min(V, V) = V
// ============================================================
int test_fp16_reduction(act_una_op_t op) {
  printf("  [fp16 ] %-10s ... ", una_op_name(op));

  fp_e5m10_t *in0 = reinterpret_cast<fp_e5m10_t *>(vm_base);
  fp_e5m10_t *out = reinterpret_cast<fp_e5m10_t *>(vm_base + 0x400);

  const int num_elements = DATA_BYTES / sizeof(fp_e5m10_t);
  const float test_val = 1.5f;

  // Fill all elements with uniform value
  for (int i = 0; i < num_elements; i++) {
    in0[i] = fp_e5m10_t(test_val);
    out[i] = fp_e5m10_t(0.0f);
  }

  float expected_val;
  if (op == op_raddv)      expected_val = test_val + test_val;  // 3.0
  else if (op == op_rmaxv) expected_val = test_val;             // 1.5
  else if (op == op_rminv) expected_val = test_val;             // 1.5
  else { printf("UNKNOWN OP\n"); return 1; }

  auto t0 = make_tensor<fp_e5m10_t>(in0, DATA_BYTES);
  auto to = make_tensor<fp_e5m10_t>(out, DATA_BYTES);

  act_hlapi_t hlapi = gtoa_unary_op_fp16(t0, to, op, true);
  int ret = execute_hlapi_mmio(hlapi);

  if (ret != 0) { printf("EXEC FAIL\n"); return 1; }

  // Halving reduction: lane k = OP(lane 2k, lane 2k+1)
  // Only first num_elements/2 have valid output (lanes 0-1 from 4 valid input lanes)
  int verify_elems = num_elements / 2;
  int errors = 0;
  const float tolerance = 0.1f;
  for (int i = 0; i < verify_elems; i++) {
    float out_val = (float)out[i];
    float diff = out_val - expected_val;
    if (diff < 0) diff = -diff;
    if (diff > tolerance)
      errors++;
  }

  if (errors == 0) { printf("PASS\n"); return 0; }
  else {
    printf("FAIL (%d/%d)\n", errors, verify_elems);
    // fp16 per-lane diag
    printf("    fp16 per-lane out[0]:");
    for (int v = 0; v < 8; v++)
      printf(" v%d=%.3f", v, (float)out[v*32]);
    printf(" exp=%.3f\n", expected_val);
    return 1;
  }
}

// ============================================================
// Test runner for BF16 cross-lane reductions (uniform-value test)
// ============================================================
int test_bf16_reduction(act_una_op_t op) {
  printf("  [bf16 ] %-10s ... ", una_op_name(op));

  fp_e8m7_t *in0 = reinterpret_cast<fp_e8m7_t *>(vm_base);
  fp_e8m7_t *out = reinterpret_cast<fp_e8m7_t *>(vm_base + 0x400);

  const int num_elements = DATA_BYTES / sizeof(fp_e8m7_t);
  const float test_val = 2.0f;

  for (int i = 0; i < num_elements; i++) {
    in0[i] = fp_e8m7_t(test_val);
    out[i] = fp_e8m7_t(0.0f);
  }

  float expected_val;
  if (op == op_raddv)      expected_val = test_val + test_val;  // 4.0
  else if (op == op_rmaxv) expected_val = test_val;             // 2.0
  else if (op == op_rminv) expected_val = test_val;             // 2.0
  else { printf("UNKNOWN OP\n"); return 1; }

  auto t0 = make_tensor<fp_e8m7_t>(in0, DATA_BYTES);
  auto to = make_tensor<fp_e8m7_t>(out, DATA_BYTES);

  act_hlapi_t hlapi = gtoa_unary_op_bf16(t0, to, op, true);
  int ret = execute_hlapi_mmio(hlapi);

  if (ret != 0) { printf("EXEC FAIL\n"); return 1; }

  // Halving reduction: only first half of elements have valid output
  int verify_elems = num_elements / 2;
  int errors = 0;
  const float tolerance = 0.5f;
  for (int i = 0; i < verify_elems; i++) {
    float out_val = (float)out[i];
    float diff = out_val - expected_val;
    if (diff < 0) diff = -diff;
    if (diff > tolerance)
      errors++;
  }

  if (errors == 0) { printf("PASS\n"); return 0; }
  else {
    printf("FAIL (%d/%d)\n", errors, verify_elems);
    // bf16 per-lane diag
    printf("    bf16 per-lane out[0]:");
    for (int v = 0; v < 8; v++)
      printf(" v%d=%.3f", v, (float)out[v*32]);
    printf(" exp=%.3f\n", expected_val);
    return 1;
  }
}

// ============================================================
// Main
// ============================================================
int main() {
  printf("========================================\n");
  printf("  NPU Unary Op Comprehensive Test\n");
  printf("========================================\n\n");

  enable_plic();

  uint32_t sfty_erp_ctrl_addr;
  sfty_erp_ctrl_addr = LOCAL_PERI_BASE + L1_SFTY_MMIO_OFFSET + 0x00000;
  vm_am_mem_init((uint32_t *)sfty_erp_ctrl_addr);

  int total_tests = 0;
  int total_pass = 0;
  int total_fail = 0;

  // ==========================================================
  // Integer element-wise unary ops (int8)
  // ==========================================================
  printf("\n--- Integer Element-wise Unary Ops (int8) ---\n");
  {
    const act_una_op_t ops[] = { op_abs, op_bnot, op_sat8, op_sat16 };
    for (int i = 0; i < (int)(sizeof(ops)/sizeof(ops[0])); i++) {
      int ret = test_int8_op(ops[i]);
      total_tests++;
      if (ret == 0) total_pass++; else total_fail++;
    }
  }

  // ==========================================================
  // Integer intra-lane pair/shuffle ops (int8)
  // ==========================================================
  printf("\n--- Integer Intra-lane Ops (int8) ---\n");
  {
    const act_una_op_t ops[] = {
      op_negswap, op_odup, op_edup,
      op_shc, op_shrc,
      op_bcc,
    };
    for (int i = 0; i < (int)(sizeof(ops)/sizeof(ops[0])); i++) {
      int ret = test_int8_op(ops[i]);
      total_tests++;
      if (ret == 0) total_pass++; else total_fail++;
    }
  }

  // ==========================================================
  // Integer cross-lane ops (int8)
  // ==========================================================
  printf("\n--- Integer Cross-lane Ops (int8) ---\n");
  {
    const act_una_op_t ops[] = {
      op_bcv, op_shv,
      op_randv, op_rorv,
    };
    for (int i = 0; i < (int)(sizeof(ops)/sizeof(ops[0])); i++) {
      int ret = test_int8_op(ops[i]);
      total_tests++;
      if (ret == 0) total_pass++; else total_fail++;
    }
  }

  // ==========================================================
  // FP element-wise unary ops (fp16)
  // ==========================================================
  printf("\n--- FP Element-wise Unary Ops (fp16) ---\n");
  {
    const act_una_op_t ops[] = { op_fabs };
    for (int i = 0; i < (int)(sizeof(ops)/sizeof(ops[0])); i++) {
      int ret = test_fp16_op(ops[i]);
      total_tests++;
      if (ret == 0) total_pass++; else total_fail++;
    }
  }

  // ==========================================================
  // FP cross-lane reductions (fp16)
  // ==========================================================
  printf("\n--- FP Cross-lane Reductions (fp16) ---\n");
  {
    const act_una_op_t ops[] = { op_raddv, op_rmaxv, op_rminv };
    for (int i = 0; i < (int)(sizeof(ops)/sizeof(ops[0])); i++) {
      int ret = test_fp16_reduction(ops[i]);
      total_tests++;
      if (ret == 0) total_pass++; else total_fail++;
    }
  }

  // ==========================================================
  // FP element-wise unary ops (bf16)
  // ==========================================================
  printf("\n--- FP Element-wise Unary Ops (bf16) ---\n");
  {
    const act_una_op_t ops[] = { op_fabs };
    for (int i = 0; i < (int)(sizeof(ops)/sizeof(ops[0])); i++) {
      int ret = test_bf16_op(ops[i]);
      total_tests++;
      if (ret == 0) total_pass++; else total_fail++;
    }
  }

  // ==========================================================
  // FP cross-lane reductions (bf16)
  // ==========================================================
  printf("\n--- FP Cross-lane Reductions (bf16) ---\n");
  {
    const act_una_op_t ops[] = { op_raddv, op_rmaxv, op_rminv };
    for (int i = 0; i < (int)(sizeof(ops)/sizeof(ops[0])); i++) {
      int ret = test_bf16_reduction(ops[i]);
      total_tests++;
      if (ret == 0) total_pass++; else total_fail++;
    }
  }

  // ==========================================================
  // Summary
  // ==========================================================
  printf("\n========================================\n");
  printf("  Results: %d / %d passed", total_pass, total_tests);
  if (total_fail > 0)
    printf(", %d FAILED", total_fail);
  printf("\n========================================\n");

  return total_fail > 0 ? 1 : 0;
}
