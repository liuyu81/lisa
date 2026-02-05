#include <iostream>
#include <vector>
#include <iomanip>
#include <algorithm> // for std::swap

// === 定义常量和类型 ===
typedef int acc_t;

const int M = 48;
const int N = 64;
const int ISIZE = 16;
const int S = 16;

// === 核心功能函数 ===

// 辅助函数：计算当前打乱后下标 k 对应的原始矩阵下标
// 输入：k (在 shuffled 张量中的线性偏移)
// 输出：target_k (在原始 row-major 矩阵中的线性偏移)
inline int get_target_index(int k) {
    // 1. 解析 k 到张量坐标 (co, ri, g, ci)
    // 张量布局: [N/ISIZE][S][M/S][ISIZE] -> [4][16][3][16]
    // 维度大小:
    //   Dim 0 (co): 4,  Stride: 16*3*16 = 768
    //   Dim 1 (ri): 16, Stride: 3*16 = 48
    //   Dim 2 (g) : 3,  Stride: 16
    //   Dim 3 (ci): 16, Stride: 1
    
    int co   = k / 768;
    int rem1 = k % 768;
    int ri   = rem1 / 48;
    int rem2 = rem1 % 48;
    int g    = rem2 / 16;
    int ci   = rem2 % 16;

    // 2. 映射回原始矩阵坐标 (r, c)
    // 逻辑：
    //   Group g, Row offset ri -> Original Row r
    //   Col Chunk co, Col offset ci -> Original Col c
    int r = g * S + ri;        // g*16 + ri
    int c = co * ISIZE + ci;   // co*16 + ci

    // 3. 计算原始矩阵线性下标
    // return r * N + c;
    return (r << 6) + c; // N=64, shift 6
}

// 核心重排函数：原地恢复矩阵
// 时间复杂度：O(TotalSize) - 每个元素搬运一次，检查环会有额外开销但常数很小
// 空间复杂度：O(1) - 不使用额外数组
void restore_matrix(acc_t* base) {
    int total_elements = M * N;

    for (int i = 0; i < total_elements; ++i) {
        // 1. 检查 i 是否是当前置换环的起点 (Cycle Leader)
        // 策略：沿着环走一圈，如果发现任何索引 j < i，则说明该环已处理过
        int curr = i;
        int next = get_target_index(curr);
        bool is_leader = true;

        while (next != i) {
            if (next < i) {
                is_leader = false;
                break;
            }
            curr = next;
            next = get_target_index(curr);
        }

        if (!is_leader) {
            continue; // 该元素已在之前的环处理中归位
        }

        // 2. 执行置换环 (Cycle Permutation)
        // 将手中的值 val 放入它应该去的位置 dest，并将 dest 处原本的值拿出来继续寻找下家
        acc_t val = base[i];
        curr = i;
        
        while (true) {
            int dest = get_target_index(curr);
            
            if (dest == i) {
                // 环结束，将最后持有的值填回起点
                base[i] = val;
                break;
            }

            // 交换：把 val 放入 base[dest]，同时让 val 持有 base[dest] 原本的值
            std::swap(val, base[dest]);
            curr = dest;
        }
    }
}

// === 测试与验证辅助函数 ===

// 初始化原始矩阵（用于生成测试数据）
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

// 打乱矩阵（复用之前的逻辑，用于构造输入）
void shuffle_matrix(const acc_t* src, acc_t* dst) {
    int groups = M / S;      
    int col_chunks = N / ISIZE; 
    int dst_idx = 0;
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

// 验证函数：比对当前内存与预期是否一致
bool verify_result(const acc_t* current, const acc_t* expected) {
    int errors = 0;
    for (int i = 0; i < M * N; ++i) {
        if (current[i] != expected[i]) {
            if (errors < 5) { // 只打印前5个错误
                int r = i / N;
                int c = i % N;
                std::cout << "Error at [" << r << "][" << c << "]: "
                          << "Expected " << expected[i] << ", Got " << current[i] << std::endl;
            }
            errors++;
        }
    }
    
    if (errors == 0) {
        std::cout << "SUCCESS: The matrix has been perfectly restored." << std::endl;
        return true;
    } else {
        std::cout << "FAILED: Found " << errors << " mismatches." << std::endl;
        return false;
    }
}

// 打印前几行预览
void print_preview(const acc_t* data, const char* label) {
    std::cout << "--- Preview: " << label << " ---" << std::endl;
    for (int r = 0; r < 3; ++r) { // 打印前3行
        std::cout << "Row " << r << ": ";
        for (int c = 0; c < 10; ++c) { // 每行前10个数
            std::cout << std::setw(3) << data[r * N + c] << " ";
        }
        std::cout << "..." << std::endl;
    }
    std::cout << "--------------------------------" << std::endl;
}

int main() {
    // 1. 准备数据
    acc_t* original_ref = new acc_t[M * N]; // 原始参考（不动）
    acc_t* working_mem = new acc_t[M * N];  // 工作内存（先打乱，再恢复）

    init_matrix(original_ref);
    
    // 2. 构造打乱的输入状态
    // 注意：实际任务中，working_mem 已经是乱的，这里我们模拟这个过程
    shuffle_matrix(original_ref, working_mem);

    std::cout << "Data shuffled. Checking preview to ensure it is NOT ordered:" << std::endl;
    print_preview(working_mem, "Shuffled Tensor");

    // 3. 执行原地恢复
    std::cout << "\nExecuting in-place restore..." << std::endl;
    restore_matrix(working_mem);

    // 4. 验证结果
    std::cout << "Restore complete. Checking preview:" << std::endl;
    print_preview(working_mem, "Restored Matrix");
    
    verify_result(working_mem, original_ref);

    // 清理
    delete[] original_ref;
    delete[] working_mem;

    return 0;
}