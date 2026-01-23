import numpy as np
import os
import sys
import time

# ================= Configuration =================
IN_SHAPE = (1, 1, 1, 256)

FILE_IN0_TENSOR = "in0.bin"
FILE_OUTPUT_CHECK_TENSOR = "out_check.bin"
FILE_OUTPUT_TENSOR = "out.bin"
# =================================================


def save_tensor_f_order(tensor, filepath):
    with open(filepath, "wb") as f:
        f.write(tensor.tobytes(order="F"))


def file_info(path):
    if not os.path.exists(path):
        return f"{path}: (missing)"
    st = os.stat(path)
    mtime = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime))
    return f"{path}: size={st.st_size} bytes, mtime={mtime}"


def sigmoid(x):
    """
    Sigmoid:
      sigmoid(x) = 1 / (1 + exp(-x))
    Compute in fp32 then cast as needed by caller.
    """
    x_fp32 = x.astype(np.float32)
    return 1.0 / (1.0 + np.exp(-x_fp32))


def read_out_auto(path, expected_elems):
    """
    Infer out.bin format by file size:
      fp16 => expected_elems * 2 bytes
      fp32 => expected_elems * 4 bytes (then cast to fp16 for comparison)
    Return: (np.ndarray fp16, fmt_string) or (None, reason)
    """
    sz = os.path.getsize(path)

    if sz == expected_elems * 2:
        return np.fromfile(path, dtype=np.float16), "fp16"

    if sz == expected_elems * 4:
        out_fp32 = np.fromfile(path, dtype=np.float32)
        return out_fp32.astype(np.float16), "fp32->fp16"

    return None, f"unknown_size={sz} (expected {expected_elems*2} for fp16 or {expected_elems*4} for fp32)"


def generate_mode():
    print("=" * 40)
    print("MODE 0: Generate")
    print("=" * 40)

    # ---- Build 256 fp16 test inputs ----
    part_neg_int = np.arange(-66, -2, dtype=np.float32)   # -66 ... -3 (64 elems)
    part_mid = np.linspace(-2.0, 2.0, 128, dtype=np.float32)  # 128 elems
    part_pos_int = np.arange(3, 67, dtype=np.float32)     # 3 ... 66 (64 elems)

    x = np.concatenate([part_neg_int, part_mid, part_pos_int], axis=0)
    assert x.size == 256, f"Input size must be 256, got {x.size}"

    tensor_in0 = x.reshape(IN_SHAPE).astype(np.float16)

    save_tensor_f_order(tensor_in0, FILE_IN0_TENSOR)
    print("[Saved]", FILE_IN0_TENSOR)

    # Golden output = sigmoid(input) (fp32 compute, store fp16)
    tensor_out_check = sigmoid(tensor_in0).astype(np.float16)
    save_tensor_f_order(tensor_out_check, FILE_OUTPUT_CHECK_TENSOR)
    print("[Saved]", FILE_OUTPUT_CHECK_TENSOR)

    print(file_info(FILE_IN0_TENSOR))
    print(file_info(FILE_OUTPUT_CHECK_TENSOR))

    # Quick preview
    flat_in = tensor_in0.flatten()
    flat_out = tensor_out_check.flatten()
    for i in range(8):
        print(f"in0[{i}]={float(flat_in[i]):.6f}, out_check[{i}]={float(flat_out[i]):.6f}")
    print("...")
    for i in range(248, 256):
        print(f"in0[{i}]={float(flat_in[i]):.6f}, out_check[{i}]={float(flat_out[i]):.6f}")


def verify_mode():
    print("=" * 40)
    print("MODE 1: Verify")
    print("=" * 40)

    if not os.path.exists(FILE_OUTPUT_CHECK_TENSOR):
        print("Please run mode 0 first (out_check.bin missing)")
        return

    if not os.path.exists(FILE_OUTPUT_TENSOR):
        print("Missing out.bin. Please run your kernel/device to generate out.bin first.")
        print(file_info(FILE_OUTPUT_CHECK_TENSOR))
        return

    golden = np.fromfile(FILE_OUTPUT_CHECK_TENSOR, dtype=np.float16)
    expected_elems = golden.size

    output, out_fmt = read_out_auto(FILE_OUTPUT_TENSOR, expected_elems)
    if output is None:
        print("Cannot parse out.bin:", out_fmt)
        print(file_info(FILE_OUTPUT_CHECK_TENSOR))
        print(file_info(FILE_OUTPUT_TENSOR))
        return

    print("out.bin interpreted as:", out_fmt)
    print(file_info(FILE_OUTPUT_CHECK_TENSOR))
    print(file_info(FILE_OUTPUT_TENSOR))

    print("golden[0:8]:", golden[:8])
    print("output[0:8]:", output[:8])

    tol = 1e-3
    diff = np.abs(golden.astype(np.float32) - output.astype(np.float32))

    if np.all(diff <= tol):
        print("Binary data matches within tolerance")
    else:
        diff_idx = int(np.where(diff > tol)[0][0])
        print("Data mismatch detected")
        print(f"First mismatch index: {diff_idx}")
        print(f"Golden value: {golden[diff_idx]}")
        print(f"Output value: {output[diff_idx]}")
        print(f"Absolute diff: {diff[diff_idx]}")
        print(f"Max abs diff: {diff.max()}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python data_gen.py 0  # generate in0.bin and out_check.bin")
        print("   or: python data_gen.py 1  # verify out.bin vs out_check.bin")
    elif sys.argv[1] == "0":
        generate_mode()
    elif sys.argv[1] == "1":
        verify_mode()
    else:
        print("Unknown mode. Use 0 or 1.")
