import gdb
import yaml
import os

# 配置基地址
XM_BASE = 0x10000000
VM_BASE = 0xf0200000
AM_BASE = 0xf0100000
DM_BASE = 0x70000000
STDOUT_START = 0x30000000
STDOUT_END = 0x30006000

mem_bases = {
    'xm': XM_BASE,
    'vm': VM_BASE,
    'am': AM_BASE,
    'dm': DM_BASE
}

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


def main():
    # 从环境变量获取 YAML 路径
    yaml_path = os.environ.get('GDB_CONFIG_YAML')

    try:
        # 连接远程并初始化
        gdb.execute("target remote localhost:3333")
        gdb.execute("set pagination off")

        # 清空标准输出
        clear_memory_range(STDOUT_START, STDOUT_END)

        # 加载 ELF
        print("[*] Loading ELF to target...")
        gdb.execute("load")

        if yaml_path: 
            load_files_to_mem_by_yaml(yaml_path) # 写入输入数据
            clear_output_mem_by_yaml(yaml_path) # 目标输出内存全写0，避免和上次结果混淆
        
        # 设置断点
        gdb.Breakpoint("exit")

        # 运行
        print("[*] Running until exit...")
        gdb.execute("continue")

        if yaml_path:  # 运行到断点后执行 Dump
            print("[*] Write finished. Dumping memory...")
            dump_files_by_yaml(yaml_path)

        # 打印标准输出
        gdb.execute(f'dump memory mem.bin {STDOUT_START} {STDOUT_END}')
        print('----------------------------------------------------')
        gdb.execute('shell strings mem.bin')
        os.remove('mem.bin')
        print('----------------------------------------------------')

    except gdb.error as e:
        print(f"GDB Runtime Error: {e}")
    finally:
        gdb.execute("quit")

if __name__ == "__main__":
    main()