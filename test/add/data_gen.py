import numpy as np
import os
import sys

# ================= Configuration =================
PIX_SHAPE = (1, 1, 1, 512)   # int8,  512 bytes
ACC_SHAPE = (1, 1, 1, 128)   # int32, 512 bytes
FP16_SHAPE = (1, 1, 1, 256)  # fp16,  512 bytes

FILE_IN0_PIX = "in0_pix.bin"
FILE_IN1_PIX = "in1_pix.bin"
FILE_OUT_PIX_GOLDEN = "out_check_pix.bin"
FILE_OUT_PIX = "out_pix.bin"

FILE_IN0_ACC = "in0_acc.bin"
FILE_IN1_ACC = "in1_acc.bin"
FILE_OUT_ACC_GOLDEN = "out_check_acc.bin"
FILE_OUT_ACC = "out_acc.bin"

FILE_IN0_FP16 = "in0_fp16.bin"
FILE_IN1_FP16 = "in1_fp16.bin"
FILE_OUT_FP16_GOLDEN = "out_check_fp16.bin"
FILE_OUT_FP16 = "out_fp16.bin"
# =================================================


def save_tensor_f_order(tensor, filepath):
    with open(filepath, "wb") as f:
        f.write(tensor.tobytes(order="F"))


def first_mismatch_bytes(golden_bytes, output_bytes):
    diff_idx = np.where(golden_bytes != output_bytes)[0]
    if diff_idx.size == 0:
        return None
    return int(diff_idx[0])


def generate_mode():
    print("=" * 40)
    print("MODE 0: Generate")
    print("=" * 40)

    rng = np.random.default_rng(20260313)

    # pix_t (int8)
    in0_pix = rng.integers(-64, 64, size=PIX_SHAPE, dtype=np.int8)
    in1_pix = rng.integers(-64, 64, size=PIX_SHAPE, dtype=np.int8)
    out_pix = (in0_pix.astype(np.int16) + in1_pix.astype(np.int16)).astype(np.int8)

    save_tensor_f_order(in0_pix, FILE_IN0_PIX)
    save_tensor_f_order(in1_pix, FILE_IN1_PIX)
    save_tensor_f_order(out_pix, FILE_OUT_PIX_GOLDEN)
    print(f"[Saved] {FILE_IN0_PIX}, {FILE_IN1_PIX}, {FILE_OUT_PIX_GOLDEN}")

    # acc_t (int32)
    in0_acc = rng.integers(-100000, 100000, size=ACC_SHAPE, dtype=np.int32)
    in1_acc = rng.integers(-100000, 100000, size=ACC_SHAPE, dtype=np.int32)
    out_acc = (in0_acc + in1_acc).astype(np.int32)

    save_tensor_f_order(in0_acc, FILE_IN0_ACC)
    save_tensor_f_order(in1_acc, FILE_IN1_ACC)
    save_tensor_f_order(out_acc, FILE_OUT_ACC_GOLDEN)
    print(f"[Saved] {FILE_IN0_ACC}, {FILE_IN1_ACC}, {FILE_OUT_ACC_GOLDEN}")

    # fp_e5m10_t (fp16)
    in0_fp16 = rng.uniform(-4.0, 4.0, size=FP16_SHAPE).astype(np.float16)
    in1_fp16 = rng.uniform(-4.0, 4.0, size=FP16_SHAPE).astype(np.float16)
    out_fp16 = (in0_fp16 + in1_fp16).astype(np.float16)

    save_tensor_f_order(in0_fp16, FILE_IN0_FP16)
    save_tensor_f_order(in1_fp16, FILE_IN1_FP16)
    save_tensor_f_order(out_fp16, FILE_OUT_FP16_GOLDEN)
    print(f"[Saved] {FILE_IN0_FP16}, {FILE_IN1_FP16}, {FILE_OUT_FP16_GOLDEN}")


def verify_mode():
    print("=" * 40)
    print("MODE 1: Verify")
    print("=" * 40)

    required_files = [
        FILE_OUT_PIX_GOLDEN,
        FILE_OUT_PIX,
        FILE_OUT_ACC_GOLDEN,
        FILE_OUT_ACC,
        FILE_OUT_FP16_GOLDEN,
        FILE_OUT_FP16,
    ]
    for path in required_files:
        if not os.path.exists(path):
            print(f"Missing file: {path}")
            return

    # 1) pix_t: byte-level strict compare
    pix_golden_b = np.fromfile(FILE_OUT_PIX_GOLDEN, dtype=np.uint8)
    pix_output_b = np.fromfile(FILE_OUT_PIX, dtype=np.uint8)
    if pix_golden_b.size != pix_output_b.size:
        print("pix_t size mismatch")
        return

    pix_idx = first_mismatch_bytes(pix_golden_b, pix_output_b)
    if pix_idx is None:
        print("pix_t check: PASS")
    else:
        print("pix_t check: FAIL")
        print(f"First mismatch byte index: {pix_idx}")
        print(f"Golden byte: 0x{pix_golden_b[pix_idx]:02x}")
        print(f"Output byte: 0x{pix_output_b[pix_idx]:02x}")
        raise SystemExit(1)

    # 2) acc_t: int32 exact compare
    acc_golden = np.fromfile(FILE_OUT_ACC_GOLDEN, dtype=np.int32)
    acc_output = np.fromfile(FILE_OUT_ACC, dtype=np.int32)
    if acc_golden.size != acc_output.size:
        print("acc_t size mismatch")
        return

    acc_diff = np.where(acc_golden != acc_output)[0]
    if acc_diff.size == 0:
        print("acc_t check: PASS")
    else:
        i = int(acc_diff[0])
        print("acc_t check: FAIL")
        print(f"First mismatch index: {i}")
        print(f"Golden: {int(acc_golden[i])}")
        print(f"Output: {int(acc_output[i])}")
        raise SystemExit(1)

    # 3) fp_e5m10_t: fp16 tolerance compare
    fp16_golden = np.fromfile(FILE_OUT_FP16_GOLDEN, dtype=np.float16)
    fp16_output = np.fromfile(FILE_OUT_FP16, dtype=np.float16)
    if fp16_golden.size != fp16_output.size:
        print("fp_e5m10_t size mismatch")
        return

    atol = 1e-3
    rtol = 1e-3
    if np.allclose(fp16_golden, fp16_output, atol=atol, rtol=rtol):
        print("fp_e5m10_t check: PASS")
    else:
        diff = np.abs(fp16_golden.astype(np.float32) - fp16_output.astype(np.float32))
        i = int(np.argmax(diff))
        print("fp_e5m10_t check: FAIL")
        print(f"First max-diff index: {i}")
        print(f"Golden: {float(fp16_golden[i])}")
        print(f"Output: {float(fp16_output[i])}")
        print(f"Abs diff: {float(diff[i])}")
        raise SystemExit(1)

    print("All dtype checks: PASS")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python data_gen.py [0|1]")
    elif sys.argv[1] == "0":
        generate_mode()
    elif sys.argv[1] == "1":
        verify_mode()
