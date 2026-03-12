import numpy as np
import os
import sys

DTYPE_INPUT  = np.int8
DTYPE_OUTPUT = np.int32

CI, L, CO, K = 16, 32, 16, 3
PAD, STRIDE  = 1, 1
L_OUT        = (L + 2 * PAD - K) // STRIDE + 1   # 32

FILE_INPUT   = "input.bin"
FILE_WEIGHTS = "weights.bin"
FILE_GOLDEN  = "golden.bin"
FILE_OUTPUT  = "output_vm.bin"


def save_bin(arr, path):
    """C-order (row-major) binary dump."""
    with open(path, 'wb') as f:
        f.write(arr.tobytes('C'))


def conv1d_ref(inp, w, pad, stride):
    """
    Reference 1D convolution (no bias).
      inp : [CI, L]          int8
      w   : [CO, CI, K]      int8
      out : [CO, L_out]      int32
    """
    ci, l = inp.shape
    co, ci2, k = w.shape
    assert ci == ci2
    l_out = (l + 2 * pad - k) // stride + 1

    inp_padded = np.pad(inp, ((0, 0), (pad, pad)), mode='constant')
    out = np.zeros((co, l_out), dtype=DTYPE_OUTPUT)
    for n in range(co):
        for p in range(l_out):
            x = inp_padded[:, p * stride: p * stride + k]   # [CI, K]
            out[n, p] = int(np.sum(x.astype(DTYPE_OUTPUT) * w[n].astype(DTYPE_OUTPUT)))
    return out


def generate():
    print("=" * 40)
    print(f"MODE 0: 生成随机数据 CI={CI} L={L} CO={CO} K={K} pad={PAD} stride={STRIDE}")
    print("=" * 40)

    rng = np.random.default_rng()
    # 范围 [-8, 8) 避免 int32 累加溢出 (CI*K = 48 items, 8*8=64, 48*64=3072 << 2^31)
    inp = rng.integers(-8, 8, size=(CI, L),      dtype=DTYPE_INPUT)
    w   = rng.integers(-8, 8, size=(CO, CI, K),  dtype=DTYPE_INPUT)

    golden = conv1d_ref(inp, w, PAD, STRIDE)

    print(f"input:   shape={inp.shape}    dtype={inp.dtype}")
    print(f"weights: shape={w.shape}  dtype={w.dtype}")
    print(f"golden:  shape={golden.shape}   dtype={golden.dtype}")

    save_bin(inp,    FILE_INPUT)
    print(f"[保存] {FILE_INPUT} OK")

    save_bin(w,      FILE_WEIGHTS)
    print(f"[保存] {FILE_WEIGHTS} OK")

    save_bin(golden, FILE_GOLDEN)
    print(f"[保存] {FILE_GOLDEN} OK")


def verify():
    print("=" * 40)
    print("MODE 1: 验证 (Golden vs Output)")
    print("=" * 40)

    for f in (FILE_GOLDEN, FILE_OUTPUT):
        if not os.path.exists(f):
            print(f"错误: {f} 不存在")
            assert False, f"missing {f}"

    golden_bytes = np.fromfile(FILE_GOLDEN, dtype=np.uint8)
    check_bytes  = np.fromfile(FILE_OUTPUT,  dtype=np.uint8)

    print(f"Golden File Size: {golden_bytes.size} bytes")
    print(f"Output File Size: {check_bytes.size} bytes")

    if golden_bytes.size != check_bytes.size:
        print(f"❌ 错误：文件大小不一致  Golden={golden_bytes.size}  Output={check_bytes.size}")
        assert False, "size mismatch"

    if np.array_equal(golden_bytes, check_bytes):
        print("✅ 成功：二进制流完全一致")
    else:
        print("❌ 失败：内容不一致")
        diff = np.where(golden_bytes != check_bytes)[0]
        fd = diff[0]
        print(f"  不一致字节数: {len(diff)}")
        print(f"  第一个不一致 Offset: {fd} (0x{fd:X})")
        print(f"  Golden: 0x{golden_bytes[fd]:02x}")
        print(f"  Output: 0x{check_bytes[fd]:02x}")
        if fd % 4 == 0 and fd + 4 <= len(golden_bytes):
            vg = golden_bytes[fd:fd+4].view(DTYPE_OUTPUT)[0]
            vo = check_bytes[fd:fd+4].view(DTYPE_OUTPUT)[0]
            print(f"  对应 int32: Golden={vg}, Output={vo}")
        # print golden vs output as [CO, L_out] matrices for diagnosis
        g = np.frombuffer(golden_bytes, dtype=DTYPE_OUTPUT).reshape(CO, L_OUT)
        o = np.frombuffer(check_bytes,  dtype=DTYPE_OUTPUT).reshape(CO, L_OUT)
        print("  Golden[0,:8] =", g[0, :8].tolist())
        print("  Output[0,:8] =", o[0, :8].tolist())
        assert False


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python data_gen.py [0|1]")
        print("  0: Generate random data")
        print("  1: Verify output against golden")
    elif sys.argv[1] == '0':
        generate()
    elif sys.argv[1] == '1':
        verify()
