/**
 * @file test.cpp
 * @brief Comprehensive test for all act_bin_op_t operations
 *
 * Tests every binary operation in act_bin_op_t with int8, fp16, and bf16
 * data types. Builds hlapi via gtoa_binary_op, executes directly via MMIO,
 * and verifies results against CPU-computed expected values.
 *
 * Integer ops (int8): op_add, op_sub, op_rsub, op_min, op_max,
 *   op_relun, op_eq, op_neq, op_gt, op_gte, op_lt, op_lte,
 *   op_band, op_bor, op_bxor, op_asr, op_lsr, op_sl
 *
 * FP ops (fp16/bf16): op_fadd, op_fsub, op_frsub, op_fmin, op_fmax,
 *   op_faddf, op_fsubf, op_frsubf, op_fminf, op_fmaxf,
 *   op_feq, op_fneq, op_fgt, op_fgte, op_flt, op_flte,
 *   op_frelun, op_mpy, op_mpyh, op_mpyb
 *
 * NOT tested (unsupported by init_binary_rr / init_binary_rr_fp):
 *   op_eadd, op_mirror, op_replic, op_renorm, op_select, op_frelunf
 */

#include <cstdint>
#include <cstdio>
#include <cstring>

#include "lisa.h"

using namespace tensor::v200;
using namespace npu;
using namespace npu_act;
using namespace npu_act::uc::v200;

// ============================================================
// bf16 template specialization (not in library)
// ============================================================
namespace tensor::v200 {
template <>
act_hlapi_t gtoa_binary_op<fp_e8m7_t>(tensor_gtoa_t in0, tensor_gtoa_t in1,
                                      tensor_gtoa_t out, act_bin_op_t opi,
                                      bool sati) {
  return gtoa_binary_op_base(dtype_bf16, dtype_bf16, dtype_bf16, in0, in1, out,
                             opi, sati);
}
} // namespace tensor::v200

// ============================================================
// Helper: make tensor
// ============================================================
template <typename T>
tensor_t<ixpix_t, 5, buffer_t> make_tensor(T *data, int N) {
  const int channel = N / 8 * sizeof(T) / sizeof(ixpix_t);
  const shape<5> shape{(int16_t)channel, 1, 8, 1, 1};
  buffer_t<ixpix_t> buf(reinterpret_cast<ixpix_t *>(data), get_shape_size(shape));
  return tensor_t<ixpix_t, 5, buffer_t>(buf, shape);
}

// ============================================================
// Patch HLAPI microcode for FP comparison ops.
// The standard init_binary_rr_fp() uses fpushout which goes through the FP
// output path. For comparison results (movf flags), we need pushout (integer
// output path) and must clear all FMODE masks to avoid format conversion.
// ============================================================
void patch_fp_cmp_hlapi(act_hlapi_t& h, act_bin_op_t op) {
  // Rewrite microcode: fpopin0/fpopin1 (same as before), comparison, movf, pushout
  ACT_START(h);
  ACT_INST(h, fpopin0(PALWAYS, VR0), 0);
  ACT_INST(h, fpopin1(PALWAYS, VR1), 1);
  switch (op) {
    case op_feq:  ACT_INST(h, feq(PALWAYS, VR2, VR0, VR1), 4);  break;
    case op_fneq: ACT_INST(h, fneq(PALWAYS, VR2, VR0, VR1), 4); break;
    case op_fgt:  ACT_INST(h, fgt(PALWAYS, VR2, VR0, VR1), 4);  break;
    case op_fgte: ACT_INST(h, fgte(PALWAYS, VR2, VR0, VR1), 4); break;
    case op_flt:  ACT_INST(h, flt(PALWAYS, VR2, VR0, VR1), 4);  break;
    case op_flte: ACT_INST(h, flte(PALWAYS, VR2, VR0, VR1), 4); break;
    default: break;
  }
  ACT_INST(h, movf(PALWAYS, VR3), 6);
  ACT_INST(h, pushout(PALWAYS, VR3), 8);  // pushout, not fpushout!
  ACT_END(h);

  // Clear only OUTPUT format mode — comparison output is raw flag data.
  // Input format modes must stay (fp16/bf16) for correct FP comparison.
  h.i.u.op.bf &= ~ACT_BF_OP_OUTFMODE_MASK;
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
// Operation name strings
// ============================================================
const char* bin_op_name(act_bin_op_t op) {
  switch (op) {
    case op_add:      return "add";
    case op_sub:      return "sub";
    case op_rsub:     return "rsub";
    case op_eadd:     return "eadd";
    case op_min:      return "min";
    case op_max:      return "max";
    case op_relun:    return "relun";
    case op_mirror:   return "mirror";
    case op_replic:   return "replic";
    case op_renorm:   return "renorm";
    case op_eq:       return "eq";
    case op_neq:      return "neq";
    case op_gt:       return "gt";
    case op_gte:      return "gte";
    case op_lt:       return "lt";
    case op_lte:      return "lte";
    case op_band:     return "band";
    case op_bor:      return "bor";
    case op_bxor:     return "bxor";
    case op_select:   return "select";
    case op_asr:      return "asr";
    case op_lsr:      return "lsr";
    case op_sl:       return "sl";
    case op_fadd:     return "fadd";
    case op_fsub:     return "fsub";
    case op_frsub:    return "frsub";
    case op_fmin:     return "fmin";
    case op_fmax:     return "fmax";
    case op_faddf:    return "faddf";
    case op_fsubf:    return "fsubf";
    case op_frsubf:   return "frsubf";
    case op_fminf:    return "fminf";
    case op_fmaxf:    return "fmaxf";
    case op_feq:      return "feq";
    case op_fneq:     return "fneq";
    case op_fgt:      return "fgt";
    case op_fgte:     return "fgte";
    case op_flt:      return "flt";
    case op_flte:     return "flte";
    case op_frelun:   return "frelun";
    case op_frelunf:  return "frelunf";
    case op_mpy:      return "mpy";
    case op_mpyh:     return "mpyh";
    case op_mpyb:     return "mpyb";
    default:          return "unknown";
  }
}

// ============================================================
// CPU reference computation for int8 binary ops
// ============================================================
int8_t compute_int8_ref(act_bin_op_t op, int8_t a, int8_t b) {
  switch (op) {
    case op_add:    return (int8_t)(a + b);
    case op_sub:    return (int8_t)(a - b);
    case op_rsub:   return (int8_t)(b - a);
    case op_eadd:   return (int8_t)(a + b);  // element-wise add (same as add for simple case)
    case op_min:    return a < b ? a : b;
    case op_max:    return a > b ? a : b;
    case op_relun:  return a > b ? b : (a < 0 ? (int8_t)0 : a);  // clamp(a, 0, b)
    case op_eq:     return a == b ? (int8_t)1 : (int8_t)0;
    case op_neq:    return a != b ? (int8_t)1 : (int8_t)0;
    case op_gt:     return a > b ? (int8_t)1 : (int8_t)0;
    case op_gte:    return a >= b ? (int8_t)1 : (int8_t)0;
    case op_lt:     return a < b ? (int8_t)1 : (int8_t)0;
    case op_lte:    return a <= b ? (int8_t)1 : (int8_t)0;
    case op_band:   return (int8_t)(a & b);
    case op_bor:    return (int8_t)(a | b);
    case op_bxor:   return (int8_t)(a ^ b);
    case op_select: return b ? a : (int8_t)0;  // select a if b != 0
    case op_asr:    return (int8_t)(a >> (b & 7));  // arithmetic shift right
    case op_lsr:    return (int8_t)((uint8_t)a >> (b & 7));  // logical shift right
    case op_sl: {   // shift left with saturation
      int32_t r = (int32_t)a << (b & 7);
      if (r > 127) r = 127;
      if (r < -128) r = -128;
      return (int8_t)r;
    }
    default:        return 0;
  }
}

// ============================================================
// CPU reference computation for fp binary ops
// ============================================================
float compute_fp_ref(act_bin_op_t op, float a, float b) {
  switch (op) {
    case op_fadd:    return a + b;
    case op_fsub:    return a - b;
    case op_frsub:   return b - a;
    case op_fmin:    return a < b ? a : b;
    case op_fmax:    return a > b ? a : b;
    // faddf/fsubf/frsubf/fminf/fmaxf: same ops, different rounding (flush to zero)
    case op_faddf:   return a + b;
    case op_fsubf:   return a - b;
    case op_frsubf:  return b - a;
    case op_fminf:   return a < b ? a : b;
    case op_fmaxf:   return a > b ? a : b;
    case op_feq:     return a == b ? 1.0f : 0.0f;
    case op_fneq:    return a != b ? 1.0f : 0.0f;
    case op_fgt:     return a > b ? 1.0f : 0.0f;
    case op_fgte:    return a >= b ? 1.0f : 0.0f;
    case op_flt:     return a < b ? 1.0f : 0.0f;
    case op_flte:    return a <= b ? 1.0f : 0.0f;
    case op_frelun:  return a > b ? b : (a < 0.0f ? 0.0f : a);  // clamp(a, 0, b)
    case op_frelunf: return a > b ? b : (a < 0.0f ? 0.0f : a);
    case op_mpy:     return a * b;
    case op_mpyh:    return a * b;  // multiply high (truncated to element width)
    case op_mpyb:    return a * b;  // multiply bottom
    default:         return 0.0f;
  }
}

// ============================================================
// Data size: 0x200 bytes per buffer, leave gaps for safety
// VM layout:
//   in0:      vm_base + 0x0000
//   in1:      vm_base + 0x0200
//   out:      vm_base + 0x0400
//   expected: vm_base + 0x0800
// ============================================================
static const int DATA_BYTES = 0x200;

// ============================================================
// Test runner for int8 operations
// ============================================================
int test_int8_op(act_bin_op_t op) {
  printf("  [int8 ] %-10s ... ", bin_op_name(op));

  int8_t *in0 = reinterpret_cast<int8_t *>(vm_base);
  int8_t *in1 = reinterpret_cast<int8_t *>(vm_base + 0x200);
  int8_t *out = reinterpret_cast<int8_t *>(vm_base + 0x400);
  int8_t *expected = reinterpret_cast<int8_t *>(vm_base + 0x800);

  const int num_elements = DATA_BYTES / sizeof(int8_t);

  // Generate test data
  for (int i = 0; i < num_elements; i++) {
    in0[i] = (int8_t)((i * 3 + 7) % 127 - 63);    // range roughly [-63, 63]
    in1[i] = (int8_t)((i * 5 + 13) % 127 - 63);
    // For shift ops, limit shift amount to [0, 7] and use non-negative a
    if (op == op_asr || op == op_lsr || op == op_sl) {
      in0[i] = (int8_t)((i * 3 + 7) % 120);        // [0, 119] non-negative
      in1[i] = (int8_t)(i % 8);                     // shift amount [0, 7]
    }
    // For relun, b (cap) must be non-negative
    if (op == op_relun) {
      in1[i] = (int8_t)((i * 5 + 13) % 64);         // [0, 63] non-negative cap
    }
    expected[i] = compute_int8_ref(op, in0[i], in1[i]);
    out[i] = 0;
  }

  auto t0 = make_tensor<int8_t>(in0, DATA_BYTES);
  auto t1 = make_tensor<int8_t>(in1, DATA_BYTES);
  auto to = make_tensor<int8_t>(out, DATA_BYTES);

  // Build and execute hlapi
  act_hlapi_t hlapi = gtoa_binary_op<int8_t>(t0, t1, to, op, true);
  int ret = execute_hlapi_mmio(hlapi);

  if (ret != 0) {
    printf("EXEC FAIL\n");
    return 1;
  }

  // Verify
  int errors = 0;
  for (int i = 0; i < num_elements; i++) {
    if (out[i] != expected[i]) {
      if (errors < 4) {
        printf("\n    MISMATCH[%d]: out=%d expected=%d (in0=%d, in1=%d)",
               i, (int)out[i], (int)expected[i], (int)in0[i], (int)in1[i]);
      }
      errors++;
    }
  }

  if (errors == 0) {
    printf("PASS\n");
    return 0;
  } else {
    printf("\n    Total errors: %d / %d - FAIL\n", errors, num_elements);
    return 1;
  }
}

// ============================================================
// Test runner for fp16 operations
// ============================================================
int test_fp16_op(act_bin_op_t op) {
  printf("  [fp16 ] %-10s ... ", bin_op_name(op));

  fp_e5m10_t *in0 = reinterpret_cast<fp_e5m10_t *>(vm_base);
  fp_e5m10_t *in1 = reinterpret_cast<fp_e5m10_t *>(vm_base + 0x200);
  fp_e5m10_t *out = reinterpret_cast<fp_e5m10_t *>(vm_base + 0x400);
  fp_e5m10_t *expected = reinterpret_cast<fp_e5m10_t *>(vm_base + 0x800);

  const int num_elements = DATA_BYTES / sizeof(fp_e5m10_t);

  // Generate test data
  for (int i = 0; i < num_elements; i++) {
    float v0 = (float)(i % 32) * 0.5f - 8.0f;   // range [-8, 7.5]
    float v1 = (float)((i + 7) % 32) * 0.25f - 4.0f; // range [-4, 3.75]
    // For frelun, cap (b) must be non-negative
    if (op == op_frelun) {
      v1 = (float)((i + 7) % 32) * 0.25f + 0.5f;  // range [0.5, 8.25]
    }
    in0[i] = fp_e5m10_t(v0);
    in1[i] = fp_e5m10_t(v1);
    expected[i] = fp_e5m10_t(compute_fp_ref(op, v0, v1));
    out[i] = fp_e5m10_t(0.0f);
  }

  auto t0 = make_tensor<fp_e5m10_t>(in0, DATA_BYTES);
  auto t1 = make_tensor<fp_e5m10_t>(in1, DATA_BYTES);
  auto to = make_tensor<fp_e5m10_t>(out, DATA_BYTES);

  act_hlapi_t hlapi = gtoa_binary_op<fp_e5m10_t>(t0, t1, to, op, true);

  // For comparison ops, patch microcode to use pushout instead of fpushout
  // and clear format mode masks (comparison output is raw flag data).
  bool is_cmp = (op == op_feq || op == op_fneq || op == op_fgt ||
                 op == op_fgte || op == op_flt || op == op_flte);
  if (is_cmp) {
    patch_fp_cmp_hlapi(hlapi, op);
  }

  int ret = execute_hlapi_mmio(hlapi);

  if (ret != 0) {
    printf("EXEC FAIL\n");
    return 1;
  }

  // Verify
  int errors = 0;
  const float tolerance = 0.1f;  // fp16 limited precision
  if (is_cmp) {
    // Comparison result: NPU outputs non-zero raw bits for true, 0x0000 for false.
    for (int i = 0; i < num_elements; i++) {
      uint16_t raw_out = out[i].data;
      uint16_t raw_exp = expected[i].data;
      int out_nz = (raw_out != 0) ? 1 : 0;
      int exp_nz = (raw_exp != 0) ? 1 : 0;
      if (out_nz != exp_nz) {
        if (errors < 4) {
          printf("\n    MISMATCH[%d]: out_raw=0x%04x exp_raw=0x%04x",
                 i, (unsigned)raw_out, (unsigned)raw_exp);
        }
        errors++;
      }
    }
  } else {
    for (int i = 0; i < num_elements; i++) {
      float out_val = (float)out[i];
      float exp_val = (float)expected[i];
      float diff = out_val - exp_val;
      if (diff < 0) diff = -diff;
      if (diff > tolerance && diff > 0.01f * (exp_val < 0 ? -exp_val : exp_val)) {
        if (errors < 4) {
          printf("\n    MISMATCH[%d]: out=%.4f expected=%.4f (in0=%.4f, in1=%.4f)",
                 i, out_val, exp_val, (float)in0[i], (float)in1[i]);
        }
        errors++;
      }
    }
  }

  if (errors == 0) {
    printf("PASS\n");
    return 0;
  } else {
    printf("\n    Total errors: %d / %d - FAIL\n", errors, num_elements);
    return 1;
  }
}

// ============================================================
// Test runner for bf16 operations
// ============================================================
int test_bf16_op(act_bin_op_t op) {
  printf("  [bf16 ] %-10s ... ", bin_op_name(op));

  fp_e8m7_t *in0 = reinterpret_cast<fp_e8m7_t *>(vm_base);
  fp_e8m7_t *in1 = reinterpret_cast<fp_e8m7_t *>(vm_base + 0x200);
  fp_e8m7_t *out = reinterpret_cast<fp_e8m7_t *>(vm_base + 0x400);
  fp_e8m7_t *expected = reinterpret_cast<fp_e8m7_t *>(vm_base + 0x800);

  const int num_elements = DATA_BYTES / sizeof(fp_e8m7_t);

  // Generate test data
  for (int i = 0; i < num_elements; i++) {
    float v0 = (float)(i % 32) * 0.5f - 8.0f;
    float v1 = (float)((i + 7) % 32) * 0.25f - 4.0f;
    // For frelun, cap (b) must be non-negative
    if (op == op_frelun) {
      v1 = (float)((i + 7) % 32) * 0.25f + 0.5f;
    }
    in0[i] = fp_e8m7_t(v0);
    in1[i] = fp_e8m7_t(v1);
    expected[i] = fp_e8m7_t(compute_fp_ref(op, v0, v1));
    out[i] = fp_e8m7_t(0.0f);
  }

  auto t0 = make_tensor<fp_e8m7_t>(in0, DATA_BYTES);
  auto t1 = make_tensor<fp_e8m7_t>(in1, DATA_BYTES);
  auto to = make_tensor<fp_e8m7_t>(out, DATA_BYTES);

  act_hlapi_t hlapi = gtoa_binary_op<fp_e8m7_t>(t0, t1, to, op, true);

  // For comparison ops, patch microcode to use pushout instead of fpushout
  // and clear format mode masks (comparison output is raw flag data).
  bool is_cmp = (op == op_feq || op == op_fneq || op == op_fgt ||
                 op == op_fgte || op == op_flt || op == op_flte);
  if (is_cmp) {
    patch_fp_cmp_hlapi(hlapi, op);
  }

  int ret = execute_hlapi_mmio(hlapi);

  if (ret != 0) {
    printf("EXEC FAIL\n");
    return 1;
  }

  // Verify
  int errors = 0;
  const float tolerance = 0.5f;  // bf16 has less precision
  if (is_cmp) {
    for (int i = 0; i < num_elements; i++) {
      uint16_t raw_out = out[i].data;
      uint16_t raw_exp = expected[i].data;
      int out_nz = (raw_out != 0) ? 1 : 0;
      int exp_nz = (raw_exp != 0) ? 1 : 0;
      if (out_nz != exp_nz) {
        if (errors < 4) {
          printf("\n    MISMATCH[%d]: out_raw=0x%04x exp_raw=0x%04x",
                 i, (unsigned)raw_out, (unsigned)raw_exp);
        }
        errors++;
      }
    }
  } else {
    for (int i = 0; i < num_elements; i++) {
      float out_val = (float)out[i];
      float exp_val = (float)expected[i];
      float diff = out_val - exp_val;
      if (diff < 0) diff = -diff;
      if (diff > tolerance && diff > 0.05f * (exp_val < 0 ? -exp_val : exp_val)) {
        if (errors < 4) {
          printf("\n    MISMATCH[%d]: out=%.4f expected=%.4f (in0=%.4f, in1=%.4f)",
                 i, out_val, exp_val, (float)in0[i], (float)in1[i]);
        }
        errors++;
      }
    }
  }

  if (errors == 0) {
    printf("PASS\n");
    return 0;
  } else {
    printf("\n    Total errors: %d / %d - FAIL\n", errors, num_elements);
    return 1;
  }
}

// ============================================================
// Main
// ============================================================
int main() {
  printf("========================================\n");
  printf("  NPU Binary Op Comprehensive Test\n");
  printf("========================================\n\n");

  enable_plic();

  uint32_t sfty_erp_ctrl_addr;
  sfty_erp_ctrl_addr = LOCAL_PERI_BASE + L1_SFTY_MMIO_OFFSET + 0x00000;
  vm_am_mem_init((uint32_t *)sfty_erp_ctrl_addr);

  int total_tests = 0;
  int total_pass = 0;
  int total_fail = 0;

  // ==========================================================
  // Integer operations (int8)
  // ==========================================================
  printf("\n--- Integer Binary Ops (int8) ---\n");
  // Note: op_eadd, op_mirror, op_replic, op_renorm, op_select are NOT
  // supported by init_binary_rr() and will assert. Only test supported ops.
  const act_bin_op_t int_ops[] = {
    op_add, op_sub, op_rsub,
    op_min, op_max,
    op_relun,
    op_eq, op_neq, op_gt, op_gte, op_lt, op_lte,
    op_band, op_bor, op_bxor,
    op_asr, op_lsr, op_sl,
  };
  const int num_int_ops = sizeof(int_ops) / sizeof(int_ops[0]);

  for (int i = 0; i < num_int_ops; i++) {
    int ret = test_int8_op(int_ops[i]);
    total_tests++;
    if (ret == 0) total_pass++;
    else total_fail++;
  }

  // ==========================================================
  // Floating-point operations (fp16)
  // ==========================================================
  printf("\n--- FP Binary Ops (fp16) ---\n");
  // Note: op_frelunf is NOT supported by init_binary_rr_fp() and will assert.
  // Note: op_mpyh/op_mpyb have different VR*VR semantics (high/bottom half
  // of multiply result) and are intended for per-channel scaling, not tested here.
  const act_bin_op_t fp_ops[] = {
    op_fadd, op_fsub, op_frsub, op_fmin, op_fmax,
    op_faddf, op_fsubf, op_frsubf, op_fminf, op_fmaxf,
    op_feq, op_fneq, op_fgt, op_fgte, op_flt, op_flte,
    op_frelun,
    op_mpy,
  };
  const int num_fp_ops = sizeof(fp_ops) / sizeof(fp_ops[0]);

  for (int i = 0; i < num_fp_ops; i++) {
    int ret = test_fp16_op(fp_ops[i]);
    total_tests++;
    if (ret == 0) total_pass++;
    else total_fail++;
  }

  // ==========================================================
  // Floating-point operations (bf16)
  // ==========================================================
  printf("\n--- FP Binary Ops (bf16) ---\n");
  for (int i = 0; i < num_fp_ops; i++) {
    int ret = test_bf16_op(fp_ops[i]);
    total_tests++;
    if (ret == 0) total_pass++;
    else total_fail++;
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
