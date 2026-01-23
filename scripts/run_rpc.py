import gdb
import os
import socket
import threading
import time
import json

# ==================== 配置项 ====================
STDOUT_START = 0x30000000
STDOUT_END = 0x30001000

# RPC 服务端配置
RPC_HOST = "0.0.0.0"  # 监听所有网卡
RPC_PORT = 8888       # RPC 端口
BUFFER_SIZE = 4096    # 数据缓冲区大小

# 全局控制变量
continue_loop = True
rpc_socket = None     # RPC 服务端 socket
client_conn = None    # 客户端连接

# ==================== 内存操作函数 ====================
def clear_memory_range(start, end):
    """清空指定内存范围的内容"""
    if start >= end:
        print("[!] Invalid memory range: start >= end")
        return
    
    try:
        length = end - start
        fill_data = b'\x00' * length
        gdb.execute(f"write memory {start:#x} {fill_data.hex()}", to_string=True)
        print(f"[+] Cleared memory range: 0x{start:08x} - 0x{end:08x}")
    except gdb.error as e:
        print(f"[!] Failed to clear memory: {e}")

def write_data_to_rpc_rx_data(data):
    """
    将数据写入目标程序的 rpc_rx_data 数组
    :param data: 要写入的字节数据
    """
    try:
        # 1. 获取 rpc_rx_data 数组的内存地址
        addr_symbol = gdb.lookup_symbol('rpc_rx_data')[0]
        if not addr_symbol:
            raise Exception("未找到 rpc_rx_data 符号，请确认目标程序已加载且符号正确")
        
        rpc_rx_addr = addr_symbol.value().address
        print(f"找到 rpc_rx_data 地址: {rpc_rx_addr}")

        # 2. 限制写入数据长度，防止缓冲区溢出
        write_len = min(len(data), BUFFER_SIZE)
        
        # 3. 逐字节写入内存
        for i in range(write_len):
            # 计算当前字节的内存地址
            current_addr = rpc_rx_addr + i
            # 将单个字节写入对应内存地址
            current_addr.assign(gdb.Value(data[i]))
        
        print(f"成功写入 {write_len} 字节到 rpc_rx_data")
        
    except Exception as e:
        print(f"写入数据失败: {str(e)}")

def read_rpc_rx_data_as_json(buffer_size=1024):
    try:
        # 1. Find the address of the rpc_rx_data variable
        # Note: Adjust the lookup method if the variable is in a specific section or namespace
        gdb.execute('set print elements 0', to_string=True)  # Do not limit output length
        value = gdb.parse_and_eval('rpc_rx_data')
        
        # 2. Get the memory address of the variable
        addr = int(value.address, 16)
        print(f"rpc_rx_data address: 0x{addr:x}")
        
        # 3. Read raw data from memory
        # Read BUFFER_SIZE bytes
        inferior = gdb.selected_inferior()
        memory_data = inferior.read_memory(addr, buffer_size)
        
        # 4. Convert to string (handle C-style strings, truncate at \0)
        # Method 1: Convert to bytes and find the position of the first \0
        byte_data = bytes(memory_data)
        null_pos = byte_data.find(b'\x00')
        if null_pos != -1:
            byte_data = byte_data[:null_pos]
        
        # Convert to string (handle possible encoding issues)
        try:
            json_str = byte_data.decode('utf-8')
        except UnicodeDecodeError:
            # Try other encodings
            json_str = byte_data.decode('latin-1')
        
        print(f"Raw string read: {json_str}")
        return json_str
            
    except gdb.error as e:
        print(f"GDB operation error: {e}")
        return None
    except Exception as e:
        print(f"Unknown error: {e}")
        return None

# ==================== RPC response 处理函数 ====================
def handle_rpc_response():
    """处理客户端发送的RPC请求"""
    print("\n[RPC] 收到客户端请求数据: ", data)
    response = {"status": "success", "message": "处理完成"}
    
    response["data"] = read_rpc_rx_data_as_json(BUFFER_SIZE)
    
    # 返回JSON响应
    return json.dumps(response).encode('utf-8')
    # 发送响应给客户端
    client_conn.sendall(response)

def rpc_server():
    """单线程RPC服务端，等待客户端连接和数据"""
    global rpc_socket, client_conn
    try:
        # 创建TCP socket
        rpc_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        rpc_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        rpc_socket.bind((RPC_HOST, RPC_PORT))
        rpc_socket.listen(1)  # 单线程只监听1个客户端
        print(f"[RPC] 服务端启动，监听 {RPC_HOST}:{RPC_PORT}")
        
        # 等待客户端连接（阻塞）
        client_conn, client_addr = rpc_socket.accept()
        print(f"[RPC] 客户端已连接: {client_addr}")
        
    except Exception as e:
        print(f"[RPC] 服务端启动失败: {e}")

# ==================== 断点回调逻辑 ====================
def breakpoint_handler(event):
    """断点触发的回调函数"""
    global continue_loop, client_conn
    if isinstance(event, gdb.BreakpointEvent):
        for bp in event.breakpoints:
            if bp.location == "rpc_data_load":
                print("\n=====================================")
                print("[+] 触发 rpc_data_load 断点，等待RPC客户端数据...")
                
                if not client_conn:
                    print("[RPC] 无客户端连接，直接恢复运行")
                    if continue_loop:
                        gdb.post_event(lambda: gdb.execute("continue"))
                    return
                
                try:
                    # 等待客户端发送数据（阻塞）
                    data = client_conn.recv(BUFFER_SIZE)
                    if not data:
                        print("[RPC] 客户端断开连接")
                        client_conn.close()
                        client_conn = None
                    else:
                        # Write RPC rquest data
                        write_data_to_rpc_rx_data(data)
                        print(f"[RPC] rquest data write")
                
                except socket.error as e:
                    print(f"[RPC] 通信错误: {e}")
            
            elif bp.location == "rpc_tx_complete":
                print("\n=====================================")
                print("[+] rpc_tx_complete breakpoint, send response...")

                if not client_conn:
                    print("[RPC] 无客户端连接，直接恢复运行")
                    if continue_loop:
                        gdb.post_event(lambda: gdb.execute("continue"))
                    return

                handle_rpc_response()

            # 恢复程序运行
            print("[+] 恢复程序运行...")
            print("=====================================\n")
            if continue_loop:
                gdb.post_event(lambda: gdb.execute("continue"))


def main():
    global continue_loop, rpc_socket, client_conn
    try:
        rpc_thread = threading.Thread(target=rpc_server)
        rpc_thread.daemon = True
        rpc_thread.start()
        time.sleep(1)  # 等待RPC服务端启动

        # 连接远程并初始化
        gdb.execute("target remote yxsh.com:3333")
        gdb.execute("set pagination off")

        # 清空标准输出
        clear_memory_range(STDOUT_START, STDOUT_END)
        
        # 加载 ELF
        print("[*] Loading ELF to target...")
        gdb.execute("load")
        
        # 5. 设置exit断点并绑定回调
        print("[*] Setting breakpoint at rpc_data_load with RPC callback...")
        bp = gdb.Breakpoint("rpc_data_load")
        if not bp.is_valid():
            print("[!] Failed to set breakpoint at rpc_data_load")
            return

        bp = gdb.Breakpoint("rpc_tx_complete")
        if not bp.is_valid():
            print("[!] Failed to set breakpoint at rpc_tx_complete")
            return
        
        # 注册断点事件监听器
        gdb.events.breakpoint.connect(breakpoint_handler)
        print("[+] Breakpoint callback registered successfully")
        
        # 6. 启动程序（首次运行）
        continue_loop = True
        print(f"[*] Starting program (RPC loop mode enabled)")
        print(f"[*] RPC server running on {RPC_HOST}:{RPC_PORT}")
        print("[*] Press Ctrl+C to stop the loop\n")
        gdb.execute("continue")
        
    except gdb.error as e:
        print(f"[!] GDB Runtime Error: {e}")
    except KeyboardInterrupt:
        # 捕获Ctrl+C，优雅终止
        continue_loop = False
        print("\n[*] Received Ctrl+C, stopping loop...")
    except Exception as e:
        print(f"[!] Unexpected Error: {e}")
    finally:
        # 关闭RPC连接
        if client_conn:
            client_conn.close()
        if rpc_socket:
            rpc_socket.close()
        print("[RPC] 服务端已关闭")

if __name__ == "__main__":
    main()