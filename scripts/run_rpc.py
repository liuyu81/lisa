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

# ==================== RPC 处理函数 ====================
def handle_rpc_request(data):
    """处理客户端发送的RPC请求"""
    print("\n[RPC] 收到客户端请求数据: ", data)
    response = {"status": "success", "message": "处理完成"}
    
    try:
        # 解析JSON格式的请求（客户端建议发送JSON）
        req = json.loads(data.decode('utf-8'))
        
    
    except json.JSONDecodeError:
        response["status"] = "error"
        response["message"] = "无效的JSON格式"
    except gdb.error as e:
        response["status"] = "error"
        response["message"] = f"GDB操作失败: {str(e)}"
    except Exception as e:
        response["status"] = "error"
        response["message"] = f"处理失败: {str(e)}"
    
    # 返回JSON响应
    return json.dumps(response).encode('utf-8')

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
            if bp.location == "rpc_request_load":
                print("\n=====================================")
                print("[+] 触发 rpc_request_load 断点，等待RPC客户端数据...")
                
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
                        # 处理RPC请求
                        response = handle_rpc_request(data)
                        # 发送响应给客户端
                        client_conn.sendall(response)
                        print(f"[RPC] 响应已发送: {response.decode('utf-8')}")
                
                except socket.error as e:
                    print(f"[RPC] 通信错误: {e}")
                
                if client_conn:
                    client_conn.close()
                    client_conn = None
                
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
        print("[*] Setting breakpoint at rpc_request_load with RPC callback...")
        bp = gdb.Breakpoint("rpc_request_load")
        if not bp.is_valid():
            print("[!] Failed to set breakpoint at rpc_request_load")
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