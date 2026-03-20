import gdb
import yaml
import os
import struct
import time

# 配置基地址
XM_BASE = 0x10000000
VM_BASE = 0xf0200000
AM_BASE = 0xf0100000
DM_BASE = 0x70000000
STDOUT_START = 0x30000000
STDOUT_END = 0x30001000
STDOUT_HEAD = STDOUT_START          # uint32_t head (total bytes written)
STDOUT_DONE = STDOUT_START + 4      # uint32_t done (1 = exited)
STDOUT_BUF = STDOUT_START + 8       # char buf[0xFF8]
STDOUT_BUF_SIZE = 0xFF8

mem_bases = {
    'xm': XM_BASE,
    'vm': VM_BASE,
    'am': AM_BASE,
    'dm': DM_BASE
}

# Accumulates all stdout text from the target for post-run trace extraction.
_stdout_buf = []

def load_files_to_mem_by_yaml(yaml_path):

    # yaml_dir_path = os.path.dirname(yaml_path)

    with open(yaml_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    inf = gdb.selected_inferior()

    for input_item in config.get('inputs', []):
        base_addr = mem_bases.get(input_item['at'].lower())
        if base_addr is None:
            print(f"Error: Unknown memory region {input_item['at']}")
            continue

        dst_addr = base_addr + input_item['addr_offset']
        # filepath = os.path.join(yaml_dir_path, input_item['file'])
        filepath = input_item['file']

        if not os.path.exists(filepath):
            print(f"Error: Input file {filepath} not found")
            continue

        with open(filepath, "rb") as f:
            content = f.read()

        print(f"[*] Writing {filepath} to {hex(dst_addr)} ({len(content)} bytes)")
        inf.write_memory(dst_addr, content)

def clear_output_mem_by_yaml(yaml_path):
    with open(yaml_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    for output_item in config.get('outputs', []):
        base_addr = mem_bases.get(output_item['at'].lower())
        if base_addr is None:
            print(f"Error: Unknown memory region {output_item['at']}")
            continue

        start_addr = base_addr + output_item['addr_offset']
        end_addr = start_addr + output_item['size']

        clear_memory_range(start_addr, end_addr)


def dump_files_by_yaml(yaml_path):

    # yaml_dir_path = os.path.dirname(yaml_path)

    with open(yaml_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    for output_item in config.get('outputs', []):
        base_addr = mem_bases.get(output_item['at'].lower())
        start_addr = base_addr + output_item['addr_offset']
        end_addr = start_addr + output_item['size']
        #  filepath = os.path.join(yaml_dir_path, output_item['file'])
        filepath = output_item['file']

        print(f"[*] Dumping {hex(start_addr)}--{hex(end_addr)} to {filepath}")
        gdb.execute(f"dump memory {filepath} {start_addr} {end_addr}")


def clear_memory_range(start_addr, end_addr):
    length = end_addr - start_addr
    assert length > 0
    # 创建全 0 的字节流
    zeros = b'\x00' * length
    # 获取当前进程并写入
    inf = gdb.selected_inferior()
    inf.write_memory(start_addr, zeros)


def read_ring_head():
    """读取 ring buffer 的 head 值"""
    try:
        inf = gdb.selected_inferior()
        raw = bytes(inf.read_memory(STDOUT_HEAD, 4))
        return struct.unpack('<I', raw)[0]
    except gdb.error:
        return 0


def flush_ring_data(last_head):
    """从 ring buffer 读取 [last_head, head) 之间的新数据并打印，返回新的 head"""
    head = read_ring_head()
    if head <= last_head:
        return last_head
    inf = gdb.selected_inferior()
    count = head - last_head
    if count > STDOUT_BUF_SIZE:
        last_head = head - STDOUT_BUF_SIZE
        count = STDOUT_BUF_SIZE

    start_off = last_head % STDOUT_BUF_SIZE
    end_off = head % STDOUT_BUF_SIZE

    if start_off < end_off:
        raw = bytes(inf.read_memory(STDOUT_BUF + start_off, count))
    else:
        part1 = bytes(inf.read_memory(STDOUT_BUF + start_off, STDOUT_BUF_SIZE - start_off))
        part2 = bytes(inf.read_memory(STDOUT_BUF, end_off))
        raw = part1 + part2

    text = raw.decode('ascii', errors='replace')
    print(text, end='', flush=True)
    _stdout_buf.append(text)
    return head


def save_chrome_trace():
    """Extract NPU trace JSON from captured stdout and save to npu_trace.json."""
    all_text = ''.join(_stdout_buf)
    begin_marker = '===NPU_TRACE_BEGIN==='
    end_marker   = '===NPU_TRACE_END==='
    bi = all_text.find(begin_marker)
    ei = all_text.find(end_marker)
    if bi < 0 or ei < 0:
        return
    json_text = all_text[bi + len(begin_marker):ei].strip()
    trace_path = os.path.join(os.getcwd(), 'npu_trace.json')
    with open(trace_path, 'w') as f:
        f.write(json_text)
    print(f"[*] Chrome trace saved to {trace_path}")


def read_done_flag():
    """读取 ring buffer 的 done 标志"""
    try:
        inf = gdb.selected_inferior()
        raw = bytes(inf.read_memory(STDOUT_DONE, 4))
        return struct.unpack('<I', raw)[0]
    except gdb.error:
        return 0


def main():
    # 从环境变量获取 YAML 路径
    yaml_path = os.environ.get('GDB_CONFIG_YAML')
    poll_interval = float(os.environ.get('GDB_POLL_INTERVAL', '0.5'))

    try:
        # 防止 GDB 在连接时因打印帧参数触发 DWARF bug 崩溃
        gdb.execute("set print frame-arguments none")

        # 连接远程并初始化
        gdb.execute("target remote yxsh.com:3333")
        gdb.execute("mon reset")
        gdb.execute("mon sleep 1000")
        gdb.execute("mon halt")
        gdb.execute("set pagination off")

        # 清空标准输出
        clear_memory_range(STDOUT_START, STDOUT_END)

        # 加载 ELF
        print("[*] Loading ELF to target...")
        gdb.execute("load")

        if yaml_path:
            load_files_to_mem_by_yaml(yaml_path) # 写入输入数据
            clear_output_mem_by_yaml(yaml_path) # 目标输出内存全写0，避免和上次结果混淆

        # 用 mon resume / mon halt 循环实现轮询
        print("[*] Running until exit...")
        print('----------------------------------------------------')

        last_head = 0
        gdb.execute("mon resume", to_string=True)

        while True:
            time.sleep(poll_interval)
            gdb.execute("mon halt", to_string=True)
            time.sleep(0.01)

            # 读取并打印新输出
            last_head = flush_ring_data(last_head)

            # 检查 done 标志（_exit 设置）
            if read_done_flag():
                break

            gdb.execute("mon resume", to_string=True)

        print('----------------------------------------------------')

        if yaml_path:  # 运行到断点后执行 Dump
            print("[*] Write finished. Dumping memory...")
            dump_files_by_yaml(yaml_path)

        save_chrome_trace()

    except gdb.error as e:
        print(f"GDB Runtime Error: {e}")
    finally:
        gdb.execute("quit")

if __name__ == "__main__":
    main()
