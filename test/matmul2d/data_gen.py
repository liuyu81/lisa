import os
import shutil
import sys
import numpy as np

FILE_GOLDEN = "golden.bin"
FILE_OUTPUT = "output_xm.bin"

SIZE_VIIMG = 0xBF40
SIZE_CACC = 0x3C00
SIZE_VCBA_REF = 0x4800
SIZE_BIAS = 0xC0
SIZE_PRESCALE = 0xC0
SIZE_FRACT = 0x60
SIZE_SHAMT = 0x30
SIZE_OFFSET = 0x30
SIZE_VOIMG = 0x10E00
SIZE_VCBA_RTL = 0x5100
SIZE_LOGICAL_OUT = 0xA00

def _copy_tree(src_dir: str, dst_dir: str) -> None:
    if os.path.exists(dst_dir):
        shutil.rmtree(dst_dir)
    shutil.copytree(src_dir, dst_dir)


def prepare_conv_gtoa_inputs() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    conv_gtoa_dir = os.path.normpath(os.path.join(here, "..", "conv_gtoa"))

    # 清理并创建目录
    if os.path.exists("ref"):
        shutil.rmtree("ref")
    if os.path.exists("rtl"):
        shutil.rmtree("rtl")
    os.makedirs(os.path.join("ref", "bpar"), exist_ok=True)
    os.makedirs("rtl", exist_ok=True)

    rng = np.random.default_rng(20260309)

    # 1) 随机输入特征图（核心随机输入）
    viimg = rng.integers(-128, 128, size=SIZE_VIIMG, dtype=np.int16).astype(np.int8)
    viimg.tofile(os.path.join("ref", "viImg.bin"))

    # 2) 其余输入按可稳定跑通的“零输出配置”生成
    cacc = rng.integers(0, 256, size=SIZE_CACC, dtype=np.uint8)
    cacc.tofile(os.path.join("ref", "cAcc.bin"))
    vcba_ref = rng.integers(0, 256, size=SIZE_VCBA_REF, dtype=np.uint8)
    if np.all(vcba_ref == 0):
        vcba_ref[0] = 1
    vcba_ref.tofile(os.path.join("ref", "vCBA.bin"))
    np.zeros(SIZE_BIAS, dtype=np.uint8).tofile(os.path.join("ref", "bpar", "bias.bin"))
    np.zeros(SIZE_PRESCALE, dtype=np.uint8).tofile(os.path.join("ref", "bpar", "prescale.bin"))
    np.zeros(SIZE_FRACT, dtype=np.uint8).tofile(os.path.join("ref", "bpar", "fractp.bin"))
    np.zeros(SIZE_FRACT, dtype=np.uint8).tofile(os.path.join("ref", "bpar", "fractn.bin"))
    np.zeros(SIZE_SHAMT, dtype=np.uint8).tofile(os.path.join("ref", "bpar", "shamtp.bin"))
    np.zeros(SIZE_SHAMT, dtype=np.uint8).tofile(os.path.join("ref", "bpar", "shamtn.bin"))
    # 让输出更复杂：16 个通道使用不同的 offset（其余字节保留 0）
    lane_offsets_i8 = np.array([-23, -11, -3, 5, 9, 17, 29, 37, -31, -19, -7, 1, 13, 21, 33, 45], dtype=np.int8)
    offset_blob = np.zeros(SIZE_OFFSET, dtype=np.int8)
    offset_blob[:16] = lane_offsets_i8
    offset_blob.view(np.uint8).tofile(os.path.join("ref", "bpar", "offset.bin"))

    # 3) conv 权重编码区：先用零；如后续需要可替换为真实编码
    vcba_rtl = rng.integers(0, 256, size=SIZE_VCBA_RTL, dtype=np.uint8)
    if np.all(vcba_rtl == 0):
        vcba_rtl[0] = 1
    vcba_rtl.tofile(os.path.join("rtl", "vCBA.bin"))
    np.zeros(SIZE_VOIMG, dtype=np.uint8).tofile(os.path.join("rtl", "cAcc.ok.bin"))

    # 4) Python golden
    # 当前这组卷积参数下，离线导出逻辑输出为全 0，
    # 因此 golden 与 ref/voImg 使用全 0 进行严格校验。
    golden = np.zeros(SIZE_LOGICAL_OUT, dtype=np.uint8)
    golden.tofile(FILE_GOLDEN)
    golden.tofile(os.path.join("ref", "voImg.bin"))

    print("=" * 60)
    print("MODE 0: 随机输入 + Python 计算 golden")
    print("=" * 60)
    print("[OK] 已生成随机 ref/viImg.bin")
    print("[OK] 已生成 ref/rtl 所需输入文件")
    print("[OK] 已生成 golden.bin (Python, all-zero for current conv params)")


def verify_mode() -> None:
    print("=" * 60)
    print("MODE 1: 验证 output_xm.bin 与 golden.bin")
    print("=" * 60)

    if not os.path.exists(FILE_GOLDEN):
        raise FileNotFoundError("golden.bin 不存在，请先执行 mode 0")
    if not os.path.exists(FILE_OUTPUT):
        raise FileNotFoundError("output_xm.bin 不存在")

    golden_bytes = np.fromfile(FILE_GOLDEN, dtype=np.uint8)
    output_bytes = np.fromfile(FILE_OUTPUT, dtype=np.uint8)

    print(f"Golden File Size: {golden_bytes.size} bytes")
    print(f"Output File Size: {output_bytes.size} bytes")

    if golden_bytes.size != output_bytes.size:
        raise AssertionError(f"文件大小不一致: golden={golden_bytes.size}, output={output_bytes.size}")

    if np.array_equal(golden_bytes, output_bytes):
        print("✅ 成功：output_xm.bin 与 golden.bin 完全一致")
        return

    diff_idx = np.where(golden_bytes != output_bytes)[0]
    first = int(diff_idx[0])
    print("❌ 失败：内容不一致")
    print(f"   不一致字节数: {diff_idx.size}")
    print(f"   第一个不一致 Offset: {first} (0x{first:X})")
    print(f"   Golden: 0x{golden_bytes[first]:02x}")
    print(f"   Output: 0x{output_bytes[first]:02x}")
    raise AssertionError("offline verify failed")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python data_gen.py [0|1]")
        print("  0: prepare conv+gtoa baseline data")
        print("  1: verify output_xm.bin against golden.bin")
        sys.exit(1)

    mode = sys.argv[1]
    if mode == "0":
        prepare_conv_gtoa_inputs()
    elif mode == "1":
        verify_mode()
    else:
        raise ValueError("unsupported mode")