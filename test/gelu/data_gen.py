import numpy as np
import os
import sys
import math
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


def gelu_exact_erf(x):
    """
    Exact GELU (erf):
      GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2)))
    Compute in fp32, then cast as needed by caller.
    """
    x_fp32 = x.astype(np.float32)
    erf_vec = np.vectorize(math.erf)
    return 0.5 * x_fp32 * (1.0 + erf_vec(x_fp32 / math.sqrt(2.0)))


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

    # Uniform 256 points in [0, 2]
    tensor_in0 = (
        np.linspace(0.0, 2.0, 256, dtype=np.float32)
        .reshape(IN_SHAPE)
        .astype(np.float16)
    )

    save_tensor_f_order(tensor_in0, FILE_IN0_TENSOR)
    print("[Saved]", FILE_IN0_TENSOR)

    # Golden output = exact GELU (compute fp32, store fp16)
    tensor_out_check = gelu_exact_erf(tensor_in0).astype(np.float16)
    save_tensor_f_order(tensor_out_check, FILE_OUTPUT_CHECK_TENSOR)
    print("[Saved]", FILE_OUTPUT_CHECK_TENSOR)

    print(file_info(FILE_IN0_TENSOR))
    print(file_info(FILE_OUTPUT_CHECK_TENSOR))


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

    # Read golden (fp16)
    golden = np.fromfile(FILE_OUTPUT_CHECK_TENSOR, dtype=np.float16)
    expected_elems = golden.size

    # Read output (auto infer fp16/fp32)
    output, out_fmt = read_out_auto(FILE_OUTPUT_TENSOR, expected_elems)
    if output is None:
        print("Cannot parse out.bin:", out_fmt)
        print(file_info(FILE_OUTPUT_CHECK_TENSOR))
        print(file_info(FILE_OUTPUT_TENSOR))
        return

    print("out.bin interpreted as:", out_fmt)
    print(file_info(FILE_OUTPUT_CHECK_TENSOR))
    print(file_info(FILE_OUTPUT_TENSOR))

    # Quick sanity: print first few values
    print("golden[0:8]:", golden[:8])
    print("output[0:8]:", output[:8])

    # Compare
    tol = 1e-3
    diff = np.abs(golden - output)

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
