#pragma once
#define ONEMB (1024 * 1024)

#ifdef RTL_ARC
static constexpr uint64_t xm_base = (uint64_t)0x10000000;
#else
static constexpr uint64_t xm_base =
    reinterpret_cast<uint64_t>(aligned_alloc(ONEMB, ONEMB));
#endif
// The VM address is a local pointer, so the higher bits of the address are
// irrelevant.
//  Therefore, we use a 1MB-aligned address to simulate a VM address.
#ifdef RTL_ARC
static uint64_t vm_base = (uint64_t)get_slice_vm_base();
#else
static constexpr uint64_t vm_base =
    reinterpret_cast<uint64_t>(aligned_alloc(ONEMB, ONEMB));
#endif

static constexpr uint64_t xm_size = 0x40000000;

static uint64_t dm_base = (uint64_t)get_fast_dccm_base();
static uint64_t am_base = (uint64_t)get_slice_am_base();
