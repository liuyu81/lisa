#pragma once
//
// ARC HW abstraction for DPI simulation
//

#include <cstdlib>
#include <string>
//#include <math.h>
using namespace std;


// interrupt callback function
void irq_callback();

namespace tensor::v200 {
  #if defined(HOST_ARC) || defined(HOST_SYSTEMC)
  template<typename T>
  T mem_read(const T* p) {
    __asm__ __volatile__("": : :"memory");
    return *p;
  }
  template<typename T>
  void mem_write(T* p, const T& d) {
    __asm__ __volatile__("": : :"memory");
    *p = d;
  }
  #endif
}

namespace npu {
  // get processor ID
  inline uint32_t hv_get_arcnum() {
    return 0;
  }
  inline uint32_t get_proc_id() {
    return 0;
  }
  inline uint32_t arcsync_coreid() {
    return 0;
  }

  // get the ARC internal fast DCCM base address
  inline char* get_fast_dccm_base() {
    return NPU_FAST_DCCM_BASE;
  }
  // get the slice local DMI DCCM base address
  inline char* get_slice_dccm_base() {
    return NPU_INTRA_SLICE_DCCM_BASE;
  }
  // get the slice VM base address
  inline char* get_slice_vm_base() {
    return NPU_INTRA_SLICE_VM_BASE;
  }
  // get the slice AM base address
  inline char* get_slice_am_base() {
    return NPU_INTRA_SLICE_AM_BASE;
  }
  // get the CSM base address
  inline char* get_csm_base() {
    return NPU_CSM_BASE;
  }
 // get the MMIO based address of an accelerator
  inline char* get_mmio_base_idma() {
    return NPU_INTRA_SLICE_IDMA_BASE;
  }
  inline char* get_mmio_base_odma() {
    return NPU_INTRA_SLICE_ODMA_BASE;
  }
  inline char* get_mmio_base_conv() {
    return NPU_INTRA_SLICE_CONV_BASE;
  }
  inline char* get_mmio_base_act() {
    return NPU_INTRA_SLICE_GTOA_BASE;
  }
  inline char* get_mmio_base_istu() {
    return NPU_INTRA_SLICE_ISTU_BASE;
  }
  inline char* get_mmio_base_ostu() {
    return NPU_INTRA_SLICE_OSTU_BASE;
  }

  inline char* get_mmio_base_stu(int idx) {
    return NPU_INTER_STU_BASE+0x1000*idx;
  }


  // translate an ARC fast DCCM pointer to a slice DCCM pointer
  template<typename T>
  inline T* fast2slice_dccm(T* p) {
    assert ((reinterpret_cast<long long>(p) & 0xf0000000) == NPU_ARC_DCCM_BASE &&  "expected fast dccm address range");
    char* pv = reinterpret_cast<char*>(p);
    pv += reinterpret_cast<long long>(NPU_INTRA_SLICE_DCCM_BASE) - reinterpret_cast<long long>(NPU_FAST_DCCM_BASE);
    return reinterpret_cast<T*>(pv);
  }
  // translate an ARC fast DCCM pointer to a global DCCM pointer
  template<typename T>
  inline T* fast2global_dccm(T* p) {
    assert ((reinterpret_cast<long long>(p) & 0xf0000000) == reinterpret_cast<long long>(NPU_FAST_DCCM_BASE) &&  "expected fast dccm address range");
    char* pv = reinterpret_cast<char*>(p);
    char* b = (char*)hv_get_core_mmio_base(hv_get_arcnum());
    pv += reinterpret_cast<long long>(b) - reinterpret_cast<long long>(NPU_FAST_DCCM_BASE);
    return reinterpret_cast<T*>(pv);
  }
  // translate fast or slice local address to global
  template<typename T>
  inline T* slice2global(T* p) {
    assert ((reinterpret_cast<long long>(p) & 0xf0000000) == reinterpret_cast<long long>(NPU_INTRA_SLICE_DCCM_BASE) &&  "expected intra slice local address range");
    // slice local pointer to NPU, 0x400000 per local bus
    char* pv = reinterpret_cast<char*>(p);
    char* b = (char*)hv_get_core_mmio_base(hv_get_arcnum());
    pv += reinterpret_cast<long long>(b) - reinterpret_cast<long long>(NPU_INTRA_SLICE_DCCM_BASE);
    return reinterpret_cast<T*>(pv);
  }

  inline void mem_barrier() {
#ifdef RTL_ARC
    // enforce strict ordering of memory transactions
    __asm__ __volatile__("": : :"memory");
#endif
  }

  //
  // Time control
  //
  // get the current time

  // run for a number of cycles
  inline void run_cycles(timestamp_t c) {

    for (int i=0; i<((int)c); i++) {
      asm("nop");
    }
  }
  // wait for a number of cycles
  inline void wait_cycles(timestamp_t c) {
    for (int i=0; i<((int)c); i++) {
      asm("nop");
    }
  }
  
    // return the MMIO base address of a slice/top
  inline void* hv_get_core_mmio_base(int32_t core_id) {
    void* p;
    if (core_id == 0 || core_id == (NPU_SLICE_NUM+1)) {
      p = NPU_INTER_SLICE_BASE + 0x06000000;
    } else {
      int i = core_id-1;
      p = NPU_INTER_SLICE_BASE + (((4*(i/NPU_NUM_SLC_PER_GRP))+(i%NPU_NUM_SLC_PER_GRP)) * 0x400000);
    }
    return p;
  }
  
}

