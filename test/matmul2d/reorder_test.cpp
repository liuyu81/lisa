#include <iostream>
#include <vector>
#include <iomanip>
#include <cstdint>
#include <cstring> // for memcpy
#include <algorithm> // for std::swap

// 强制使用 32 位有符号整数，避免结构体对齐问题
typedef int32_t acc_t;

// 定义常量
const int M = 48;
const int N = 64;
const int ISIZE = 16;
const int S = 16;

// 计算打乱后的线性索引 k 对应的原始矩阵线性索引
// Tensor Layout: [N/ISIZE][S][M/S][ISIZE] -> [4][16][3][16]
// Input: k (0 to 3071)
// Output: Target Index in MxN matrix (0 to 3071)
inline int get_target_index(int k) {
    // 维度大小
    // Dim0 (ColChunk): 4
    // Dim1 (RowInGroup): 16
    // Dim2 (Group): 3
    // Dim3 (ColInChunk): 16
    
    // 1. 反解张量坐标
    // 步长计算:
    // Stride0 = 16 * 3 * 16 = 768
    // Stride1 = 3 * 16 = 48
    // Stride2 = 16
    // Stride3 = 1
    
    int co   = k / 768;
    int rem1 = k % 768;
    
    int ri   = rem1 / 48;
    int rem2 = rem1 % 48;
    
    int g    = rem2 / 16;
    int ci   = rem2 % 16;

    // 2. 映射回原始矩阵坐标 (r, c)
    // Group g 的起始行是 g*S
    // 当前行是起始行 + ri
    int r = g * S + ri;
    
    // ColChunk co 的起始列是 co*ISIZE
    // 当前列是起始列 + ci
    int c = co * ISIZE + ci;

    // 3. 返回线性坐标 (Row-Major)
    return r * N + c;
}

// 核心重排函数
void restore_matrix(void* base_ptr) {
    // 强制转换为 int32_t 指针，确保步长为 4 字节
    acc_t* base = (acc_t*)base_ptr;
    int total_elements = M * N;

    for (int i = 0; i < total_elements; ++i) {
        // Cycle Leader Detection (环起点检测)
        // 我们沿着置换环走，检查是否只有当前下标 i 是环中最小的。
        // 如果遇到任何 j < i，说明这个环之前已经处理过了，跳过。
        
        int curr = i;
        int next = get_target_index(curr);
        
        // 如果 next == i，说明元素就在它该在的位置（Self-loop），无需移动，直接继续
        if (next == i) {
            continue;
        }

        bool is_leader = true;
        
        // 检查环的前驱节点
        // 注意：这里为了效率，我们向前搜索。
        // 实际上只要顺着环走一圈，看有没有比 i 小的索引即可。
        int scan = next;
        while (scan != i) {
            if (scan < i) {
                is_leader = false;
                break;
            }
            scan = get_target_index(scan);
        }

        if (!is_leader) {
            continue;
        }

        // 执行置换环
        // 这里的逻辑是：把手里的值 val 放到它该去的地方 dest。
        // 然后拿起 dest 地方原来的值，继续找它该去的地方。
        acc_t val = base[i];
        curr = i;

        while (true) {
            int dest = get_target_index(curr);

            if (dest == i) {
                // 环闭合，把最后持有的值填回起点
                base[i] = val;
                break;
            }

            // 交换：把 val 放入 dest，并取出 dest 原有的值到 val
            std::swap(val, base[dest]);
            
            // 下一步处理刚刚取出的值
            curr = dest;
        }
    }
}

// ==========================================
// 以下是测试代码，用于验证逻辑正确性
// ==========================================

void init_matrix(acc_t* matrix) {
    for (int r = 0; r < M; ++r) {
        for (int c = 0; c < N; ++c) {
            acc_t val;
            if (c < 32) val = (r + 1) + c;
            else        val = -(32 + r) + (c - 32);
            matrix[r * N + c] = val;
        }
    }
}

// 模拟题目描述的打乱逻辑
void shuffle_matrix(const acc_t* src, acc_t* dst) {
    int groups = M / S;      
    int col_chunks = N / ISIZE; 
    int dst_idx = 0;
    // 逻辑：N方向分块 -> M方向组内行遍历 -> 组遍历 -> 行内块遍历
    for (int co = 0; co < col_chunks; ++co) {
        for (int ri = 0; ri < S; ++ri) {
            for (int group = 0; group < groups; ++group) {
                int row_idx = group * S + ri;
                for (int ci = 0; ci < ISIZE; ++ci) {
                    dst[dst_idx++] = src[row_idx * N + (co * ISIZE + ci)];
                }
            }
        }
    }
}

int main() {
    acc_t* original = new acc_t[M * N];
    acc_t* shuffled = new acc_t[M * N]; // 这块内存模拟你传入的 base

    // 1. 生成正确答案
    init_matrix(original);

    // 2. 生成乱序数据 (模拟你的输入)
    shuffle_matrix(original, shuffled);

    std::cout << "Data shuffled. First 4 elements of shuffled data (Verify input):" << std::endl;
    std::cout << shuffled[0] << " " << shuffled[1] << " " << shuffled[2] << " " << shuffled[3] << std::endl;

    // 3. 执行原地恢复
    std::cout << "Restoring..." << std::endl;
    restore_matrix(shuffled);

    // 4. 验证
    int errors = 0;
    for (int i = 0; i < M * N; ++i) {
        if (shuffled[i] != original[i]) {
            std::cout << "Error at index " << i << ": Expected " << original[i] 
                      << ", Got " << shuffled[i] << std::endl;
            errors++;
            if (errors > 5) break;
        }
    }

    if (errors == 0) {
        std::cout << "SUCCESS! Matrix restored correctly." << std::endl;
        
        // 打印前几行预览
        std::cout << "\nPreview Row 0:" << std::endl;
        for(int c=0; c<N; ++c) std::cout << shuffled[c] << " ";
        std::cout << std::endl;
    } else {
        std::cout << "FAILED! Total errors: " << errors << std::endl;
    }

    delete[] original;
    delete[] shuffled;
    return 0;
}