/*************************************************************************/
/**                                                                     **/
/** Copyright (C) 2021-2023 Synopsys, Inc.                              **/
/** All Rights Reserved.                                                **/
/**                                                                     **/
/** This Synopsys software and all associated documentation are         **/
/** proprietary to Synopsys, Inc. and may only be used pursuant to the  **/
/** terms and conditions of a written license agreement with Synopsys,  **/
/** Inc. All other use, reproduction, modification, or distribution of  **/
/** this Synopsys software or the associated documentation is strictly  **/
/** prohibited.                                                         **/
/**                                                                     **/
/*************************************************************************/

/*
 * arcsync_utils.hpp
 *
 * File defining ARCsync API
 *
 */
#ifndef ARCSYNC_UTILS_PORTED_H_
#define ARCSYNC_UTILS_PORTED_H_

#include <stdint.h>

#include "npu_defines.hpp"  // NOLINT [build/include_subdir]
#include "npu_config.hpp"   // NOLINT [build/include_subdir]

#ifndef CORE_NUM
#define CORE_NUM                           (ARCSYNC_NUM_CLUSTER * ARCSYNC_MAX_CORES_PER_CL)
#endif

#define ARCSYNC_AS_BLD_CFG                  (ARCSYNC_ADDR)
#define ARCSYNC_AS_NUM_CORE_CL0_3           (ARCSYNC_ADDR + 0x4)
#define ARCSYNC_AS_NUM_CORE_CL4_7           (ARCSYNC_ADDR + 0x8)
#define ARCSYNC_FS_PASSWD                   (ARCSYNC_ADDR + 0x34)
#define ARCSYNC_FS_DIAG                     (ARCSYNC_ADDR + 0x38)
#define ARCSYNC_FS_ERR_STATUS               (ARCSYNC_ADDR + 0x3C)
#define ARCSYNC_FS_CTRL                    (ARCSYNC_ADDR + 0x40)
#define ARCSYNC_ADDR_GFRC_ENABLE            (ARCSYNC_ADDR + 0x20)
#define ARCSYNC_ADDR_GFRC_CLEAR             (ARCSYNC_ADDR + 0x24)
#define ARCSYNC_ADDR_GFRC_READ_LO           (ARCSYNC_ADDR + 0x28)
#define ARCSYNC_ADDR_GFRC_READ_HI           (ARCSYNC_ADDR + 0x2C)

#define ARCSYNC_ADDR_CL_ENABLE              (0x1000 + ARCSYNC_ADDR)
#define ARCSYNC_ADDR_CL_GRP_CLK_EN          (0x1000 + ARCSYNC_ADDR + 4 * ARCSYNC_NUM_CLUSTER)
#define ARCSYNC_ADDR_CL_GRP_RESET           (0x1000 + ARCSYNC_ADDR + 8 * ARCSYNC_NUM_CLUSTER)


#define ARCSYNC_BASE_ADDR_CSM               (0x1000 + ARCSYNC_ADDR + 16 * ARCSYNC_NUM_CLUSTER)
#define ARCSYNC_BASE_ADDR_CL_PERIPH         (0x1000 + ARCSYNC_ADDR + 20 * ARCSYNC_NUM_CLUSTER)

#define ARCSYNC_ADDR_PMU_SET_RSTCNT         (0x1000 + ARCSYNC_ADDR + 32 * ARCSYNC_NUM_CLUSTER)
#define ARCSYNC_ADDR_PMU_SET_PUCNT          (0x1000 + ARCSYNC_ADDR + 36 * ARCSYNC_NUM_CLUSTER)
#define ARCSYNC_ADDR_PMU_SET_PDCNT          (0x1000 + ARCSYNC_ADDR + 40 * ARCSYNC_NUM_CLUSTER)

#define ARCSYNC_BASE_ADDR_CORE_PMODE        (ARCSYNC_ADDR + 0x2000)
#define ARCSYNC_BASE_ADDR_CORE_RUN          (ARCSYNC_BASE_ADDR_CORE_PMODE + 4 * CORE_NUM)
#define ARCSYNC_BASE_ADDR_CORE_HALT         (ARCSYNC_BASE_ADDR_CORE_PMODE + 8 * CORE_NUM)
#define ARCSYNC_BASE_ADDR_BOOT_IVB_LO       (ARCSYNC_BASE_ADDR_CORE_PMODE + 12 * CORE_NUM)
#define ARCSYNC_BASE_ADDR_BOOT_IVB_HI       (ARCSYNC_BASE_ADDR_CORE_PMODE + 16 * CORE_NUM)
#define ARCSYNC_BASE_ADDR_CORE_STATUS       (ARCSYNC_BASE_ADDR_CORE_PMODE + 20 * CORE_NUM)
#define ARCSYNC_BASE_ADDR_CORE_RESET        (ARCSYNC_BASE_ADDR_CORE_PMODE + 24 * CORE_NUM)
#define ARCSYNC_BASE_ADDR_CORE_CLK_EN       (ARCSYNC_BASE_ADDR_CORE_PMODE + 28 * CORE_NUM)

#define ARCSYNC_BASE_ADDR_EID_SEND_EVENT_0  (ARCSYNC_ADDR + 0x4000)
#define ARCSYNC_BASE_ADDR_EID_SEND_EVENT_1  (ARCSYNC_BASE_ADDR_EID_SEND_EVENT_0 + 4 * CORE_NUM)
#define ARCSYNC_BASE_ADDR_EID_RAISE_IRQ_0   (ARCSYNC_BASE_ADDR_EID_SEND_EVENT_0 + 16 * CORE_NUM)
#define ARCSYNC_BASE_ADDR_EID_ACK_IRQ_0     (ARCSYNC_BASE_ADDR_EID_SEND_EVENT_0 + 20 * CORE_NUM)
#define ARCSYNC_BASE_ADDR_EID_RAISE_IRQ_1   (ARCSYNC_BASE_ADDR_EID_SEND_EVENT_0 + 24 * CORE_NUM)
#define ARCSYNC_BASE_ADDR_EID_ACK_IRQ_1     (ARCSYNC_BASE_ADDR_EID_SEND_EVENT_0 + 28 * CORE_NUM)

#define ARCSYNC_BASE_ADDR_AC_NOTIFY_SRC     (ARCSYNC_BASE_ADDR_EID_SEND_EVENT_0 + 48 * CORE_NUM)
#define ARCSYNC_BASE_ADDR_AC_ACK_IRQ        (ARCSYNC_BASE_ADDR_EID_SEND_EVENT_0 + 52 * CORE_NUM)
#define ARCSYNC_BASE_ADDR_AC_CONFIG         (ARCSYNC_ADDR + 0x8000)
#define ARCSYNC_BASE_ADDR_AC_CONTROL        (ARCSYNC_ADDR + 0x9000)

#define ARCSYNC_AC_CTRL_SIZE_NON_4KB_ALIGN  ((CORE_NUM * ARCSYNC_NUM_ATOMIC_CNT) << 2)
#define ARCSYNC_AC_CTRL_SIZE_4KB_RESIDUE    (ARCSYNC_AC_CTRL_SIZE_NON_4KB_ALIGN & 0xFFF)
#define ARCSYNC_AC_CTRL_SIZE_4KB_QUOTIENT   (ARCSYNC_AC_CTRL_SIZE_NON_4KB_ALIGN >> 12)
#define ARCSYNC_AC_CTRL_SIZE_4KB_ALIGN      (ARCSYNC_AC_CTRL_SIZE_4KB_QUOTIENT << 12) + ((ARCSYNC_AC_CTRL_SIZE_4KB_RESIDUE != 0) ? 4096 : 0 )
#define ARCSYNC_BASE_ADDR_MAP_VM_VPROC      (ARCSYNC_BASE_ADDR_AC_CONTROL + ARCSYNC_AC_CTRL_SIZE_4KB_ALIGN)

#define ARCSYNC_VM_CONFIG_SIZE_NON_4KB_ALIGN   ((ARCSYNC_VIRT_MACHINES * ARCSYNC_VIRT_PROC) << 2)
#define ARCSYNC_VM_CONFIG_SIZE_4KB_RESIDUE     (ARCSYNC_VM_CONFIG_SIZE_NON_4KB_ALIGN & 0xFFF)
#define ARCSYNC_VM_CONFIG_SIZE_4KB_QUOTIENT    (ARCSYNC_VM_CONFIG_SIZE_NON_4KB_ALIGN >> 12)
#define ARCSYNC_VM_CONFIG_SIZE_4KB_ALIGN       (ARCSYNC_VM_CONFIG_SIZE_4KB_QUOTIENT << 12) + ((ARCSYNC_VM_CONFIG_SIZE_4KB_RESIDUE != 0) ? 4096 : 0)
#define ARCSYNC_BASE_ADDR_VM0_EID              (ARCSYNC_BASE_ADDR_MAP_VM_VPROC + ARCSYNC_VM_CONFIG_SIZE_4KB_ALIGN)
#define ARCSYNC_BASE_ADDR_VM0_EID_SEND_EVENT_0  ARCSYNC_BASE_ADDR_VM0_EID
#define ARCSYNC_BASE_ADDR_VM0_EID_RAISE_IRQ_0  (ARCSYNC_BASE_ADDR_VM0_EID_SEND_EVENT_0 + 16 * ARCSYNC_VIRT_PROC)
#define ARCSYNC_BASE_ADDR_VM0_EID_ACK_IRQ_0    (ARCSYNC_BASE_ADDR_VM0_EID_SEND_EVENT_0 + 20 * ARCSYNC_VIRT_PROC)
#define ARCSYNC_BASE_ADDR_VM0_AC_NOTIFY_SRC    (ARCSYNC_BASE_ADDR_VM0_EID_SEND_EVENT_0 + 48 * ARCSYNC_VIRT_PROC)
#define ARCSYNC_BASE_ADDR_VM0_AC_ACK_IRQ       (ARCSYNC_BASE_ADDR_VM0_EID_SEND_EVENT_0 + 52 * ARCSYNC_VIRT_PROC)
#define ARCSYNC_BASE_ADDR_VM0_AC_CONTROL       (ARCSYNC_BASE_ADDR_VM0_EID_SEND_EVENT_0 + 56 * ARCSYNC_VIRT_PROC + 4 * (ARCSYNC_NUM_ATOMIC_CNT/ARCSYNC_VIRT_MACHINES))

#define ARCSYNC_ADDR_VM0_GFRC_LO               (ARCSYNC_BASE_ADDR_VM0_EID_SEND_EVENT_0 + 40 * ARCSYNC_VIRT_PROC)
#define ARCSYNC_ADDR_VM0_GFRC_HI               (ARCSYNC_BASE_ADDR_VM0_EID_SEND_EVENT_0 + 40 * ARCSYNC_VIRT_PROC + 4)


void arcsync_mmio_write(uint32_t* p, const uint32_t d) {
  mem_write((int*)p, d);
}

int arcsync_mmio_read(int* p) {
  return mem_read(p);
}

void arcsync_set_vm_map(const unsigned vmid, const unsigned receiver_vpid, const unsigned mapped_cluster) {
  // set vm map table
  uint32_t* r = (uint32_t*)(ARCSYNC_BASE_ADDR_MAP_VM_VPROC + (((vmid*ARCSYNC_VIRT_PROC) + receiver_vpid)<<2));
  uint32_t value = (1<<31) | mapped_cluster;
  arcsync_mmio_write(r, value);
}

void arcsync_send_virt_event(const unsigned vmid, const unsigned receiver_vpid) {
  uint32_t* addr = (uint32_t*)(ARCSYNC_BASE_ADDR_VM0_EID_SEND_EVENT_0 + (vmid<<12) + (receiver_vpid<<2));
  uint32_t value = 1;
  // Trigger pulse event. No ack will be received from the recipient
  arcsync_mmio_write(addr, value);
}

void arcsync_core_intvbase(const unsigned coreid, const uint32_t ivb) {
  uint32_t* addr = (uint32_t*)(ARCSYNC_BASE_ADDR_BOOT_IVB_LO + coreid * 4);
  uint32_t value = ivb >> 10;
//   assert((ivb & 0x3FF) == 0);  // 10 LSB must be 0
  arcsync_mmio_write(addr, value);
}

int arcsync_core_status(unsigned coreid) {
  int* addr = (int*)(ARCSYNC_BASE_ADDR_CORE_STATUS + coreid * 4);
  return arcsync_mmio_read(addr);
}



#endif  // ARCSYNC_COMMON_ARCSYNC_UTILS_HPP_
