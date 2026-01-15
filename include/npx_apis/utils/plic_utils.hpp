#pragma once
#ifndef PLIC_UTILS
#define PLIC_UTILS
#include "npu_mem_map_define.hpp"

enum class InterruptIDs {
  ODMA=47,
  IDMA=46,
  GTOA=45,
  CONV=44,
  Error=40,
};

static inline void enable_plic() {
  uint32_t v = 0xffffffff;
  uint32_t* pplic=(uint32_t*)L1_PLIC_BASE;
  mem_write(pplic+40,(uint32_t)3);
  mem_write(pplic+44,(uint32_t)3);
  mem_write(pplic+45,(uint32_t)3);
  mem_write(pplic+46,(uint32_t)3);
  mem_write(pplic+47,(uint32_t)3);
  mem_write(pplic+0x2000/4,v);
  mem_write(pplic+0x2004/4,v);
}

static inline bool is_interrupt_pending(uint32_t id) {
  uint64_t* pplic=(uint64_t*)(L1_PLIC_BASE+0x1000U);
  uint64_t pending =mmio_read(pplic);
  return (pending>>id)&1;
}

static inline bool is_interrupt_pending(InterruptIDs id) {
  return is_interrupt_pending((uint32_t)id);
}

static inline bool is_any_interrupt_pending() {
  uint64_t* pplic=(uint64_t*)(L1_PLIC_BASE+0x1000U);
  uint64_t pending =mmio_read(pplic);
  return pending>0;
}


static inline int wait_for(uint32_t id, uint32_t max_times) {
  while (max_times--) {
    if (is_interrupt_pending(id)) {
      return 0;
    }
  }
  return -1;
}


static inline int wait_for(InterruptIDs id, uint32_t max_times = 0xffff) {
  return wait_for(uint32_t(id), max_times);
}

static inline void plic_clear(uint8_t id) {
  uint8_t* p_mclaim=(uint8_t*)(L1_PLIC_BASE+0x200004U);
  auto claimed=mmio_read(p_mclaim);
  // make claimed interrupt be completed
  mmio_write(p_mclaim, claimed);
  // printf("CONV Pending = %d\n", is_interrupt_pending(InterruptIDs::CONV));  
  // printf("GTOA Pending = %d\n", is_interrupt_pending(InterruptIDs::GTOA));
  // printf("IDMA Pending = %d\n", is_interrupt_pending(InterruptIDs::IDMA));
  // printf("ODMA Pending = %d\n", is_interrupt_pending(InterruptIDs::ODMA));  
}

static inline void plic_clear(InterruptIDs id) {
  plic_clear(uint8_t(id));
}

#endif
