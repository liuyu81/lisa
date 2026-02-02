import gdb
import os
import socket
import threading
import time
import json

# ==================== 配置项 ====================
STDOUT_START = 0x30000000
STDOUT_END = 0x30001000

LLAMA_DATA_SIZE = 0x20000    # 128k

LLAMA_DATA_RX_START = 0x10000000
LLAMA_DATA_TX_START = LLAMA_DATA_RX_START + LLAMA_DATA_SIZE

# RPC 服务端配置
RPC_HOST = "0.0.0.0"  # 监听所有网卡
RPC_PORT = 8972       # RPC 端口

# 全局控制变量
continue_loop = True
rpc_socket = None     # RPC 服务端 socket
client_conn = None    # 客户端连接

def clear_memory_range(start_addr, end_addr):
    length = end_addr - start_addr
    assert length > 0
    # 创建全 0 的字节流
    zeros = b'\x00' * length
    # 获取当前进程并写入
    inf = gdb.selected_inferior()
    inf.write_memory(start_addr, zeros)

def write_data_to_rpc_rx_data(data):
    try:
        write_len = min(len(data), LLAMA_DATA_SIZE)
        if write_len == 0:
            print("no data write to rpc_rx_data")
            return

        inf = gdb.selected_inferior()  # 获取当前调试的目标进程/内核（inferior）
        # 批量写入：起始地址 + 原始二进制数据 + 写入长度
        inf.write_memory(LLAMA_DATA_RX_START, data[:write_len], write_len)
        
        print(f"成功写入 {write_len} 字节到 rpc_rx_data")
        
    except Exception as e:
        print(f"写入数据失败: {str(e)}")

def read_rpc_tx_data_as_json(buffer_size=1024):
    try:
        # Read LLAMA_DATA_SIZE bytes
        inferior = gdb.selected_inferior()
        memory_data = inferior.read_memory(LLAMA_DATA_TX_START, buffer_size)
        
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
    print("\n[RPC] handle_rpc_response")
    response = {"status": "success"}
    
    response["data"] = read_rpc_tx_data_as_json(LLAMA_DATA_SIZE)
    
    try:
        # 1. 读取RPC数据并解析为JSON（捕获数据读取/解析异常）
        data = read_rpc_tx_data_as_json(LLAMA_DATA_SIZE)
        # 读取成功则更新响应为成功态，赋值数据
        response["data"] = data
        
        # 2. JSON序列化+UTF-8编码（捕获序列化/编码异常）
        response_bytes = json.dumps(response).encode('utf-8')
        
        # 3. 网络发送数据（捕获连接断开/发送失败等网络异常）
        client_conn.sendall(response_bytes)
        print("[RPC] 响应发送成功")
    
    except json.JSONDecodeError as e:
        # 捕获JSON解析失败异常（如读取的原始数据非合法JSON格式）
        response["status"] = f"JSON解析失败: {str(e)}"
        print(f"[RPC 错误] {response['error']}")
    
    except OSError as e:
        # 捕获网络相关异常（sendall失败、连接断开、端口异常等）
        response["status"] = f"网络发送失败: {str(e)}"
        print(f"[RPC 错误] {response['error']}")
    
    except Exception as e:
        # 捕获其他所有未预期的异常（兜底，避免程序崩溃）
        response["status"] = f"处理失败: {str(e)}"
        print(f"[RPC 错误] {response['error']}")

def rpc_server():
    """单线程RPC服务端，等待客户端连接和数据"""
    global rpc_socket, client_conn
    try:
        # 创建TCP socket
        rpc_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        rpc_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        rpc_socket.bind((RPC_HOST, RPC_PORT))
        rpc_socket.listen(5)
        print(f"[RPC] 服务端启动，监听 {RPC_HOST}:{RPC_PORT}")
        
        while True:
            try:
                # 阻塞等待新的客户端连接
                client_conn, client_addr = rpc_socket.accept()
                print(f"[RPC] 新客户端已连接: {client_addr}")
                
            except KeyboardInterrupt:
                # 捕获Ctrl+C，优雅退出
                print("\n[RPC] 接收到退出信号，正在关闭服务端...")
                break
            except Exception as e:
                #print(f"[RPC] 接受客户端连接时出错: {e}")
                continue  # 出错后继续等待下一个连接
                
    except Exception as e:
        print(f"[RPC] 服务端启动失败: {e}")
    finally:
        # 确保关闭服务端socket
        if rpc_socket:
            rpc_socket.close()
            print("[RPC] 服务端已关闭")

# ==================== 断点回调逻辑 ====================
def breakpoint_handler(bp_location):
    global continue_loop, client_conn
    # 打印标准输出
    gdb.execute(f'dump memory mem.bin {STDOUT_START} {STDOUT_END}')
    print('----------------------------------------------------')
    gdb.execute('shell strings mem.bin')
    os.remove('mem.bin')
    print('----------------------------------------------------')
    clear_memory_range(STDOUT_START, STDOUT_END)

    try:
        if not client_conn:
            print("[RPC] 无客户端连接，直接恢复运行")
            return

        if bp_location == "rpc_data_load":
            print("\n=====================================")
            print("[+] rpc_data_load breakpoint, receive rpc data...")
            try:
                data = client_conn.recv(LLAMA_DATA_SIZE)
                if not data:
                    print("[RPC] 客户端断开连接")
                    client_conn.close()
                    client_conn = None
                else:
                    # Write RPC rquest data
                    print(f"[RPC] rquest data write: {data}")
                    write_data_to_rpc_rx_data(data)
            
            except socket.error as e:
                print(f"[RPC] 通信错误: {e}")            
        elif bp_location == "rpc_tx_complete":
            print("\n=====================================")
            print("[+] rpc_tx_complete breakpoint, send response...")
            handle_rpc_response()
            
    except Exception as e:
        print(f"[!] Breakpoint Handler Error: {e}")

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
        bp1 = gdb.Breakpoint("rpc_data_load")
        if not bp1.is_valid():
            print("[!] Failed to set breakpoint at rpc_data_load")
            return

        bp2 = gdb.Breakpoint("rpc_tx_complete")
        if not bp2.is_valid():
            print("[!] Failed to set breakpoint at rpc_tx_complete")
            return
        
        # 注册断点事件监听器
        bp1.commands = (
                            "python\n"
                            "from __main__ import breakpoint_handler\n"
                            "breakpoint_handler('rpc_data_load')\n"
                            "end\n"
                            "continue"
                        )

        bp2.commands = (
                            "python\n"
                            "from __main__ import breakpoint_handler\n"
                            "breakpoint_handler('rpc_tx_complete')\n"
                            "end\n"
                            "continue"
                        )
        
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
        #gdb.execute("quit")

if __name__ == "__main__":
    main()