import re
import struct
import os
import sys

# 类型映射表
# 键：源文件中的类型名称
# 值：struct 格式字符 (B=1字节, H=2字节, I=4字节)
# 注意：全部使用无符号格式(B/H/I)打包，因为在二进制文件中，
# 0xFF 既代表无符号的 255，也代表有符号的 -1，二进制位是一样的。
# 使用无符号格式可以避免 Python 对负数范围的检查报错。
TYPE_MAP = {
    # --- 8-bit (1 byte) ---
    'pix_t':    'B',
    'coef_t':   'B',
    'int8_t':   'B',
    'uint8_t':  'B',
    'char':     'B',
    
    # --- 16-bit (2 bytes) ---
    'int16_t':  'H',
    'uint16_t': 'H',
    'short':    'H',
    
    # --- 32-bit (4 bytes) ---
    'acc_t':    'I',  # 你特别指出的 32位类型
    'int32_t':  'I',
    'uint32_t': 'I',
    'int':      'I',
}

def convert_single_file(input_path):
    """
    读取 .mhex 文件并生成同名的 .bin 文件
    """
    # 检查扩展名是否正确（虽然如果是目录扫描进来的肯定正确，但如果是直接指定文件的需检查）
    if not input_path.endswith('.mhex'):
        print(f"[跳过] 文件不是 .mhex 结尾: {input_path}")
        return

    # 生成输出文件路径： xxx.mhex -> xxx.bin
    # 使用 os.path.splitext 智能去除后缀
    file_root, _ = os.path.splitext(input_path)
    output_path = file_root + ".bin"

    print(f"正在转换: {os.path.basename(input_path)} -> {os.path.basename(output_path)}")

    try:
        with open(input_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
    except Exception as e:
        print(f"  [错误] 无法读取文件: {e}")
        return

    # 正则表达式说明：
    # \(\s*([a-zA-Z0-9_]+)\s*\)  -> 匹配 (type)，捕获类型名
    # \s*0x([0-9a-fA-F]+)        -> 匹配 0x数值，捕获十六进制部分
    pattern = re.compile(r'\(\s*([a-zA-Z0-9_]+)\s*\)\s*0x([0-9a-fA-F]+)')
    
    binary_data = bytearray()
    match_count = 0
    
    # 遍历所有匹配项
    for match in pattern.finditer(content):
        dtype = match.group(1)
        hex_val = match.group(2)
        
        # 1. 获取该类型对应的 struct 格式 (B, H, 或 I)
        fmt = TYPE_MAP.get(dtype)
        
        if fmt:
            try:
                # 将十六进制字符串转为整数
                val = int(hex_val, 16)
                
                # 2. 打包为二进制数据
                # '<' 表示小端序 (Little Endian), ARM/x86 常用
                packed_bytes = struct.pack(f'<{fmt}', val)
                
                binary_data += packed_bytes
                match_count += 1
            except ValueError:
                print(f"  [警告] 数值格式错误: {hex_val}")
            except struct.error:
                # 如果数值太大（例如 32位数值赋给了 8位类型），struct.pack 可能会报错
                print(f"  [警告] 数值 0x{hex_val} 超出 {dtype} ({fmt}) 的范围，已跳过。")
        else:
            # 如果遇到了 TYPE_MAP 中没有定义的类型
            print(f"  [警告] 未知数据类型: {dtype} (数值: 0x{hex_val})，已跳过。")

    # 只有解析到数据才写入文件
    if match_count > 0:
        try:
            with open(output_path, 'wb') as f_out:
                f_out.write(binary_data)
            print(f"  [成功] 生成 {len(binary_data)} 字节。")
        except Exception as e:
            print(f"  [错误] 写入文件失败: {e}")
    else:
        print("  [提示] 文件中未找到符合格式的数据，未生成 bin 文件。")

def main():
    # 检查命令行参数
    if len(sys.argv) < 2:
        print("使用方法:")
        print("  python mhex2bin.py <文件路径.mhex>")
        print("  python mhex2bin.py <包含mhex的目录路径>")
        return

    input_arg = sys.argv[1]

    # 情况 1: 输入是一个目录
    if os.path.isdir(input_arg):
        print(f"--- 扫描目录: {input_arg} ---")
        # 获取目录下所有文件
        files = os.listdir(input_arg)
        found = False
        for file_name in files:
            # 只处理 .mhex 结尾的文件
            if file_name.endswith('.mhex'):
                found = True
                full_path = os.path.join(input_arg, file_name)
                convert_single_file(full_path)
        
        if not found:
            print("该目录下没有找到 .mhex 文件。")

    # 情况 2: 输入是一个文件
    elif os.path.isfile(input_arg):
        convert_single_file(input_arg)

    # 情况 3: 路径无效
    else:
        print(f"错误: 路径不存在 -> {input_arg}")

if __name__ == "__main__":
    main()