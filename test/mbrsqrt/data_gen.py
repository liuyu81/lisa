import numpy as np
import os
import sys

# ================= Configuration =================
IN_SHAPE = (1, 1, 1, 128)

FILE_IN0_TENSOR = "in0.bin"
FILE_IN1_TENSOR = "in1.bin"
FILE_SCALE_TENSOR = "scale.bin"
FILE_OUTPUT_CHECK_TENSOR = "out_check.bin"
FILE_OUTPUT_TENSOR = "out.bin"
# =================================================


def save_tensor_f_order(tensor, filepath):
    with open(filepath, "wb") as f:
        f.write(tensor.tobytes(order="F"))


def generate_mode():
    print("=" * 40)
    print("MODE 0: Generate")
    print("=" * 40)

    tensor_in0 = np.arange(0,128, dtype=np.float16).reshape(IN_SHAPE, order="F")
    # tensor_in0 = np.full(IN_SHAPE, 0, dtype=np.float16)
    save_tensor_f_order(tensor_in0, FILE_IN0_TENSOR)
    print(f"[Saved] {FILE_IN0_TENSOR}")

    tensor_in1 = np.zeros(IN_SHAPE, dtype=np.float16, order="F")
    flat = tensor_in1.reshape(-1, order="F")  
    flat[0:16] = 5396   # 0–15
    # tensor_in1 = np.full(IN_SHAPE, 0, dtype=np.float16)

    save_tensor_f_order(tensor_in1, FILE_IN1_TENSOR)
    print(f"[Saved] {FILE_IN1_TENSOR}")

    tensor_scale = np.full(IN_SHAPE, 2/0.01361, dtype=np.float32)
    save_tensor_f_order(tensor_scale, FILE_SCALE_TENSOR)
    print(f"[Saved] {FILE_SCALE_TENSOR}")

    tensor_out_check = tensor_in0 + tensor_in1
    save_tensor_f_order(tensor_out_check, FILE_OUTPUT_CHECK_TENSOR)
    print(f"[Saved] {FILE_OUTPUT_CHECK_TENSOR}")


def verify_mode():
    print("=" * 40)
    print("MODE 1: Verify")
    print("=" * 40)

    if not os.path.exists(FILE_OUTPUT_CHECK_TENSOR):
        print("Please run mode 0 first")
        return

    golden = np.fromfile(FILE_OUTPUT_CHECK_TENSOR, dtype=np.float16)
    output = np.fromfile(FILE_OUTPUT_TENSOR, dtype=np.float16)

    if golden.size != output.size:
        print("Size mismatch")
        return

    tol = 0.001

    diff = np.abs(golden - output)

    if np.all(diff <= tol):
        print("Binary data matches within tolerance")
    else:
        print("Data mismatch detected")
        diff_idx = np.where(diff > tol)[0][0]
        print(f"First mismatch index: {diff_idx}")
        print(f"Golden value: {golden[diff_idx]}")
        print(f"Output value: {output[diff_idx]}")
        print(f"Absolute diff: {diff[diff_idx]}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python data_gen.py 0")
    elif sys.argv[1] == "0":
        generate_mode()
    elif sys.argv[1] == "1":
        verify_mode()
