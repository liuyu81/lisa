#include <cstdio>
#include <cstdint>
#include <cinttypes>
#include <type_traits>

// 假设 array 的定义类似 std::array 或者具备 size() 和 operator[]
// 这里为了编译通过，如果您有特定的 array 实现，请替换。
// 仅作 dumper 逻辑演示。

class hlapi_dumper
{
public:
    hlapi_dumper() {}
    ~hlapi_dumper() {}

    void dump_conv_hlapi(const conv_hlapi_i_t& hlapi) {
        printf("================ CONV HLAPI DUMP ================\n");
        
        // 1. Common HLAPI parameters
        dump_common(hlapi.common);

        // 2. Iterators
        print_shape("Iter Loops", hlapi.iter);

        // 3. Feature Map Info
        printf("[Feature Map]\n");
        printf("  FM Ptr:          0x%04x\n", get_local_ptr(hlapi.fm_ptr));
        dump_buf("FM Buf", hlapi.fm_buf);
        print_shape("FM Pad Lim", hlapi.fm_padlim);
        print_shape("FM Pad Pos", hlapi.fm_padpos);
        print_shape("FM Pad Offsets", hlapi.fm_pdoffsets);
        print_shape("FM Data Offsets", hlapi.fm_doffsets);

        // 4. Padding Info
        printf("[Padding]\n");
        printf("  Pad Ptr:         0x%04x\n", get_local_ptr(hlapi.pad_ptr));
        printf("  PD0 (Aligned):   0x%04x\n", hlapi.pd0);

        // 5. Quadrant Info
        printf("[Quadrant]\n");
        print_shape("Quad Iter", hlapi.quad_iter);
        for (size_t i = 0; i < 4; ++i) {
            dump_quadrant(i, hlapi.quad_data[i]);
        }

        // 6. Coefficients
        printf("[Coefficients]\n");
        print_shape("Coeff Iter", hlapi.cf_iter);
        print_shape("Coeff Offsets", hlapi.cf_offsets);
        printf("  Coeff Ptr:       0x%04x\n", get_local_ptr(hlapi.cf_ptr));

        // 7. Accumulator & Control
        printf("[Misc]\n");
        printf("  Acc Ptr:         0x%04x\n", hlapi.acc_ptr);
        printf("  Bitfields (BF):  0x%08x\n", hlapi.bf);
        
        printf("=================================================\n");
    }

private:
    // --- Helpers to access private data (Hack for dumper) ---
    
    // 强制读取 localptr_t 的私有 uint16_t ptr
    template<typename T>
    static uint16_t get_local_ptr(const localptr_t<T>& p) {
        return *(reinterpret_cast<const uint16_t*>(&p));
    }

    // 强制读取 globalptr_t 的私有 uint64_t ptr
    template<typename T>
    static uint64_t get_global_ptr(const globalptr_t<T>& p) {
        return *(reinterpret_cast<const uint64_t*>(&p));
    }

    // --- Formatting Helpers ---

    void dump_common(const hlapi_i_t& common) {
        printf("[Common]\n");
        printf("  Next HLAPI:      0x%016" PRIx64 "\n", get_global_ptr(common.next));
        printf("  Ctrl:            0x%08x\n", common.ctrl);
        // 假设 trace_id_t 是某种整数，如果不是请强转或修改格式
        printf("  Trace ID:        0x%x\n", (uint32_t)common.id); 
    }

    template<typename T>
    void dump_buf(const char* name, const buf_t<T>& buf) {
        // buf_t 包含 base (localptr) 和 len
        // 注意：这里假设 buf.base 是 tensor::v200::localptr_t，结构同 localptr_t
        uint16_t base_addr = *(reinterpret_cast<const uint16_t*>(&buf.base));
        printf("  %-15s: Base=0x%04x, Len=%u\n", name, base_addr, buf.len);
    }

    void dump_quadrant(size_t index, const quadrant_t& quad) {
        // quadrant_t 包含 shape<3> pdoffs 和 aoffset_t doffs
        char prefix[32];
        snprintf(prefix, sizeof(prefix), "  Quad[%zu] P.Offs", index);
        print_shape(prefix, quad.pdoffs);
        printf("  Quad[%zu] D.Offs: %d\n", index, quad.doffs);
    }

    // 打印 shape/array 的通用模板
    // 假设 array<T, N> 能够通过 range-based for 循环或者下标访问
    template <typename ArrayType>
    void print_shape(const char* name, const ArrayType& arr) {
        printf("  %-15s: [", name);
        
        // 尝试推导数组大小，如果是 std::array 风格
        // 这里使用更通用的迭代器风格，或者你可以用 sizeof(arr)/sizeof(arr[0])
        const size_t size = sizeof(arr) / sizeof(arr[0]);
        
        for (size_t i = 0; i < size; ++i) {
            // 将值强转为 int 输出，适应 int16_t, uint16_t 等
            printf("%d", (int)arr[i]); 
            if (i < size - 1) {
                printf(", ");
            }
        }
        printf("]\n");
    }
};