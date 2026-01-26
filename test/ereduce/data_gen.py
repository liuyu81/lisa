import numpy as np
import os
import sys

# ================= Configuration =================
IN_SHAPE = (1, 1, 1, 1024)

FILE_IN0_TENSOR = "in.bin"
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

    tensor_in0 = np.zeros(IN_SHAPE, dtype=np.float16, order="F")
    flat = tensor_in0.reshape(-1, order="F")  
    block_size = 128
    win = 16
    num_blocks = flat.size // block_size

    # 每个 block 的 0-15 对应一个值
    vals = [
        9.6875,
        71.6875,
        197.75,
        387.75,641.5,959.5,1342,1788
        # 继续加：block3, block4 ...
    ]

    # 不够就补 0
    if len(vals) < num_blocks:
        vals = vals + [0.0] * (num_blocks - len(vals))

    for b in range(num_blocks):
        base = b * block_size
        v = np.float16(vals[b])

        flat[base : base + win] = v   # 0–15

    save_tensor_f_order(tensor_in0, FILE_IN0_TENSOR)
    print(f"[Saved] {FILE_IN0_TENSOR}")
    
    tensor_out_check = tensor_in0.copy()
    save_tensor_f_order(tensor_out_check, FILE_OUTPUT_CHECK_TENSOR)
    print(f"[Saved] {FILE_OUTPUT_CHECK_TENSOR}")

    # tensor_out_check = tensor_in0 + tensor_in1
    # save_tensor_f_order(tensor_out_check, FILE_OUTPUT_CHECK_TENSOR)
    # print(f"[Saved] {FILE_OUTPUT_CHECK_TENSOR}")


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
