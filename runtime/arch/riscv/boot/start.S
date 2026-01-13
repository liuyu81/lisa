/**
 * Copyright 2026 WuXi Esiontech Co., LTD. All Rights Reserved.
 *
 * Files may be governed under different licenses. Please review
 * individual file for details.
 */

#include "asm/asm.h"

    .macro COPY_LOADABLE_SECTION name
        COPY_RANGE_ADDR __\name\()_load_start, __\name\()_start, __\name\()_end
    .endm

    .macro ZERO_SECTION name
        ZERO_RANGE_ADDR __\name\()_start, __\name\()_end
    .endm

    .extern plat_arch_nascent_init
    .extern plat_init

    .section .text.init.entry, "ax", %progbits
    .global _start

_start:
    .cfi_sections       .debug_frame
    .cfi_startproc
    .cfi_undefined ra

    ZERO_GPR

    // TODO(generate PIE code)
    la t0, plat_arch_nascent_init
    jalr t0

    .balign 4
    lla t0, _early_trap_vector
    csrw mtvec, t0

    la sp, __stack_top
    andi sp, sp, -16

    ZERO_SECTION bss
    ZERO_SECTION stack

    li t0, -1
    csrc mie, t0
    csrc mip, t0

    csrr t1, misa

    /* Clear delegation CSRs is support user mode interrupts (N extension)
     * or supervisor mode (S extension) */
    lui t2, 0x42 // ISA(N | S)
    and t2, t2, t1
    beqz t2, 1f
    csrc mideleg, t0
    csrc medeleg, t0

1:
    /* clear satp (supervisor address translation and protection) register
     * if supervisor mode is supported. */
    lui t3, 0x40
    and t3, t3, t1
    beqz t3, 1f
    csrc satp, t3
1:

    la a0, __libc_fini_array
    call atexit
    call __libc_init_array

    call plat_init
    call main
    call exit

1:
    wfi
    j 1b
    .rept 8
    nop
    .endr

    .cfi_endproc

    .section .text.init, "ax", %progbits
    .weak plat_nascent_init

plat_arch_nascent_init:
    ret

    .global _early_trap_vector
    .balign 8
_early_trap_vector:
    .cfi_sections      .debug_frame
    .cfi_startproc

    csrr t0, mcause
    csrr t1, mepc
    csrr t2, mtval
    j _early_trap_vector

    .rept 4
    nop
    .endr

    .cfi_endproc
