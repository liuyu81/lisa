#pragma once


#ifndef RISCV_PROGRAM_INCLUDED
#define RISCV_PROGRAM_INCLUDED

#include "npu_defines.hpp"
#include <cstdint>
#include <cstddef>
#include <assert.h>

// forward typedefs
namespace npu {
template<typename T> struct ctrl_dma_regs;
}
namespace npu_conv {
struct conv_hlapi_t;
}
namespace npu_act {
struct act_hlapi_t;
}
namespace npu_dma {
struct dma_hlapi_t;
}
namespace npu_stu {
struct stu_hlapi_t;
}


namespace npu {
typedef uint32_t timestamp_t;
typedef uint32_t vm_context_t;
struct pcontext_t {
  inline pcontext_t() = default;
  inline pcontext_t(const pcontext_t&) = default;
  inline pcontext_t(int p, char* d, int b) {
    dbg_id    = b;
    proc_id   = p;
    dccm_base = d;
  }
  int   dbg_id;    // unique id for debugging
  int   proc_id;   // virtual process ID
  char* dccm_base; // base address of DCCM
};

void* hv_get_core_mmio_base(int32_t core_id);

char* get_fast_dccm_base();
// get the slice local DMI DCCM base address
char* get_slice_dccm_base();
// get the slice VM base address
char* get_slice_vm_base();
// get the slice AM base address
char* get_slice_am_base();
// get the CSM base address
char* get_csm_base();
// get the MMIO based address of an accelerator
char* get_mmio_base_conv();
char* get_mmio_base_act();
char* get_mmio_base_idma();
char* get_mmio_base_odma();
char* get_mmio_base_stu(int);

unsigned char* mem_read(unsigned char* dst, const unsigned char* src, size_t len);
void mem_write(unsigned char* dst, const unsigned char* src, size_t len);
unsigned char* dget_ptr(unsigned char* ptr);

//
// Inline functions to convert between memory spaces
//
// convert from fast DCCM to slice local DCCM
template<typename T> T* fast2slice_dccm(T*);
// convert from fast DCCM to slice global DCCM
template<typename T> T* fast2global_dccm(T*);
// slice local address space to NPU level address space conversion

}
#include "riscv_program_inline.hpp"

#endif