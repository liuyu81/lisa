import numpy as np
import os
import sys
import time

# ================= Configuration =================
# int8, 1 channel vector (16 channels), input W=8, output W=6
# kernel=3, stride=1, no padding  =>  out_W = (8 - 3) / 1 + 1 = 6
IN_W      = 8
OUT_W     = 6
KERNEL_W  = 3
STRIDE_W  = 1
CHANNELS  = 16   # one ixpix_t = 16 int8 channels

FILE_IN0_TENSOR          = "in0.bin"
FILE_OUTPUT_CHECK_TENSOR = "out_check.bin"
FILE_OUTPUT_TENSOR       = "out.bin"
# =================================================


def file_info(path):
    if not os.path.exists(path):
        return f"{path}: (missing)"
    st = os.stat(path)
    mtime = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime))
    return f"{path}: size={st.st_size} bytes, mtime={mtime}"


def maxpool1d_golden(inp, kernel, stride):
    """
    inp   : (W, C) int8 numpy array
    return: (out_W, C) int8 array
    out_W  = (W - kernel) // stride + 1
    """
    W, C = inp.shape
    out_W = (W - kernel) // stride + 1
    out = np.stack(
        [inp[w * stride : w * stride + kernel].max(axis=0) for w in range(out_W)],
        axis=0,
    ).astype(np.int8)
    return out


def generate_mode():
    print("=" * 40)
    print("MODE 0: Generate")
    print("=" * 40)

    # Generate deterministic increasing data: 1,2,3,...
    total = IN_W * CHANNELS
    tensor_in0 = np.arange(1, total + 1, dtype=np.int16).astype(np.int8)
    tensor_in0 = tensor_in0.reshape(IN_W, CHANNELS)

    # Memory layout: (W, C)
    tensor_in0.tofile(FILE_IN0_TENSOR)
    print("[Saved]", FILE_IN0_TENSOR, f"  shape={tensor_in0.shape}")

    # Golden: 1D max pooling
    tensor_out_check = maxpool1d_golden(tensor_in0, KERNEL_W, STRIDE_W)
    tensor_out_check.tofile(FILE_OUTPUT_CHECK_TENSOR)
    print("[Saved]", FILE_OUTPUT_CHECK_TENSOR, f"  shape={tensor_out_check.shape}")

    print(file_info(FILE_IN0_TENSOR))
    print(file_info(FILE_OUTPUT_CHECK_TENSOR))

    # Print preview
    print("Input tensor:")
    print(tensor_in0)

    print("Golden output:")
    print(tensor_out_check)


def verify_mode():
    print("=" * 40)
    print("MODE 1: Verify")
    print("=" * 40)

    if not os.path.exists(FILE_OUTPUT_CHECK_TENSOR):
        print("Please run mode 0 first (out_check.bin missing)")
        return

    if not os.path.exists(FILE_OUTPUT_TENSOR):
        print("Missing out.bin. Please run the device to generate out.bin first.")
        print(file_info(FILE_OUTPUT_CHECK_TENSOR))
        return

    golden = np.fromfile(FILE_OUTPUT_CHECK_TENSOR, dtype=np.int8)  # OUT_W*CHANNELS bytes
    output_raw = np.fromfile(FILE_OUTPUT_TENSOR, dtype=np.int8)    # may be padded (TNSVSIZE-aligned)

    print(file_info(FILE_OUTPUT_CHECK_TENSOR))
    print(file_info(FILE_OUTPUT_TENSOR))

    # Trim output to the valid OUT_W positions (hardware may write extra padding positions)
    valid_bytes = OUT_W * CHANNELS
    if output_raw.size < valid_bytes:
        print(f"Output too small: got {output_raw.size} bytes, expected >= {valid_bytes}")
        return
    output = output_raw[:valid_bytes]

    print("golden[0:16] (pos0):", golden[:16])
    print("output[0:16] (pos0):", output[:16])

    if np.array_equal(golden, output):
        print("Binary data matches exactly")
    else:
        diff_idx = int(np.where(golden != output)[0][0])
        print("Data mismatch detected")
        print(f"First mismatch index : {diff_idx} (pos={diff_idx // CHANNELS}, ch={diff_idx % CHANNELS})")
        print(f"Golden value         : {golden[diff_idx]}")
        print(f"Output value         : {output[diff_idx]}")
        print(f"Total mismatches     : {np.sum(golden != output)} / {golden.size}")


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
