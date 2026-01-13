/**
 * Copyright 2026 WuXi Esiontech Co., LTD. All Rights Reserved.
 *
 * Files may be governed under different licenses. Please review
 * individual file for details.
 */

#ifndef ARCH_RISCV__ASM_ASM__H
#define ARCH_RISCV__ASM_ASM__H

#include "encoding.h"

// clang-format off

#ifdef __ASSEMBLER__
#define __ASM_STR(x)	x
#else
#define __ASM_STR(x)	#x
#endif

#if __riscv_xlen == 64
#define __REG_SEL(a, b)	__ASM_STR(a)
#elif __riscv_xlen == 32
#define __REG_SEL(a, b)	__ASM_STR(b)
#else
#error "Unexpected __riscv_xlen"
#endif

#define REG_L		__REG_SEL(ld, lw)
#define REG_S		__REG_SEL(sd, sw)
#define REG_SC		__REG_SEL(sc.d, sc.w)
#define REG_AMOSWAP_AQ	__REG_SEL(amoswap.d.aq, amoswap.w.aq)
#define REG_ASM		__REG_SEL(.dword, .word)
#define SZREG		__REG_SEL(8, 4)
#define LGREG		__REG_SEL(3, 2)

#if __SIZEOF_POINTER__ == 8
#ifdef __ASSEMBLER__
#define RISCV_PTR		.dword
#define RISCV_SZPTR		8
#define RISCV_LGPTR		3
#else
#define RISCV_PTR		".dword"
#define RISCV_SZPTR		"8"
#define RISCV_LGPTR		"3"
#endif
#elif __SIZEOF_POINTER__ == 4
#ifdef __ASSEMBLER__
#define RISCV_PTR		.word
#define RISCV_SZPTR		4
#define RISCV_LGPTR		2
#else
#define RISCV_PTR		".word"
#define RISCV_SZPTR		"4"
#define RISCV_LGPTR		"2"
#endif
#else
#error "Unexpected __SIZEOF_POINTER__"
#endif

#if (__SIZEOF_INT__ == 4)
#define RISCV_INT		__ASM_STR(.word)
#define RISCV_SZINT		__ASM_STR(4)
#define RISCV_LGINT		__ASM_STR(2)
#else
#error "Unexpected __SIZEOF_INT__"
#endif

#if (__SIZEOF_SHORT__ == 2)
#define RISCV_SHORT		__ASM_STR(.half)
#define RISCV_SZSHORT		__ASM_STR(2)
#define RISCV_LGSHORT		__ASM_STR(1)
#else
#error "Unexpected __SIZEOF_SHORT__"
#endif

#ifdef __ASSEMBLER__

/* Common assembly source macros */

/*
 * NOP sequence
 */
.macro	nops, num
	.rept	\num
	nop
	.endr
.endm

#ifdef CONFIG_SMP
#ifdef CONFIG_32BIT
#define PER_CPU_OFFSET_SHIFT 2
#else
#define PER_CPU_OFFSET_SHIFT 3
#endif

.macro ASM_PER_CPU dst sym tmp
	REG_L \tmp, TASK_TI_CPU_NUM(tp)
	slli  \tmp, \tmp, PER_CPU_OFFSET_SHIFT
	la    \dst, __per_cpu_offset
	add   \dst, \dst, \tmp
	REG_L \tmp, 0(\dst)
	la    \dst, \sym
	add   \dst, \dst, \tmp
.endm
#else /* CONFIG_SMP */
.macro ASM_PER_CPU dst sym tmp
	la    \dst, \sym
.endm
#endif /* CONFIG_SMP */

.macro LOAD_PER_CPU dst ptr tmp
	asm_per_cpu \dst \ptr \tmp
	REG_L \dst, 0(\dst)
.endm

#ifdef CONFIG_SHADOW_CALL_STACK
/* gp is used as the shadow call stack pointer instead */
.macro LOAD_GLOBAL_POINTER
.endm
#else
/* load __global_pointer to gp */
.macro LOAD_GLOBAL_POINTER
.option push
.option norelax
	la gp, __global_pointer$
.option pop
.endm
#endif /* CONFIG_SHADOW_CALL_STACK */

.macro ZERO_GPR
  li x10, 0
  mv x1, x10
  mv x2, x10
  mv x3, x10
  mv x4, x10
  mv x5, x10
  mv x6, x10
  mv x7, x10
  mv x8, x10
  mv x9, x10
  mv x11, x10
  mv x12, x10
  mv x13, x10
  mv x14, x10
  mv x15, x10
  mv x16, x10
  mv x17, x10
  mv x18, x10
  mv x19, x10
  mv x20, x10
  mv x21, x10
  mv x22, x10
  mv x23, x10
  mv x24, x10
  mv x25, x10
  mv x26, x10
  mv x27, x10
  mv x28, x10
  mv x29, x10
  mv x30, x10
  mv x31, x10
.endm

	/* save all GPs except x1 ~ x5 */
.macro save_from_x6_to_x31
  REG_S x6,  PT_T1(sp)
  REG_S x7,  PT_T2(sp)
  REG_S x8,  PT_S0(sp)
  REG_S x9,  PT_S1(sp)
  REG_S x10, PT_A0(sp)
  REG_S x11, PT_A1(sp)
  REG_S x12, PT_A2(sp)
  REG_S x13, PT_A3(sp)
  REG_S x14, PT_A4(sp)
  REG_S x15, PT_A5(sp)
  REG_S x16, PT_A6(sp)
  REG_S x17, PT_A7(sp)
  REG_S x18, PT_S2(sp)
  REG_S x19, PT_S3(sp)
  REG_S x20, PT_S4(sp)
  REG_S x21, PT_S5(sp)
  REG_S x22, PT_S6(sp)
  REG_S x23, PT_S7(sp)
  REG_S x24, PT_S8(sp)
  REG_S x25, PT_S9(sp)
  REG_S x26, PT_S10(sp)
  REG_S x27, PT_S11(sp)
  REG_S x28, PT_T3(sp)
  REG_S x29, PT_T4(sp)
  REG_S x30, PT_T5(sp)
  REG_S x31, PT_T6(sp)
.endm

	/* restore all GPs except x1 ~ x5 */
.macro restore_from_x6_to_x31
  REG_L x6,  PT_T1(sp)
  REG_L x7,  PT_T2(sp)
  REG_L x8,  PT_S0(sp)
  REG_L x9,  PT_S1(sp)
  REG_L x10, PT_A0(sp)
  REG_L x11, PT_A1(sp)
  REG_L x12, PT_A2(sp)
  REG_L x13, PT_A3(sp)
  REG_L x14, PT_A4(sp)
  REG_L x15, PT_A5(sp)
  REG_L x16, PT_A6(sp)
  REG_L x17, PT_A7(sp)
  REG_L x18, PT_S2(sp)
  REG_L x19, PT_S3(sp)
  REG_L x20, PT_S4(sp)
  REG_L x21, PT_S5(sp)
  REG_L x22, PT_S6(sp)
  REG_L x23, PT_S7(sp)
  REG_L x24, PT_S8(sp)
  REG_L x25, PT_S9(sp)
  REG_L x26, PT_S10(sp)
  REG_L x27, PT_S11(sp)
  REG_L x28, PT_T3(sp)
  REG_L x29, PT_T4(sp)
  REG_L x30, PT_T5(sp)
  REG_L x31, PT_T6(sp)
.endm

.macro COPY_RANGE_ADDR from_start, to_start, to_end
  la t0, \from_start
  la t1, \to_start
  la t2, \to_end

  beq t0, t1, 2f
  beq t1, t2, 2f

1:
  REG_L t3, 0(t0)
  addi t0, t0, SZREG
  REG_S t3, 0(t1)
  addi t1, t1, SZREG
  bltu t1, t2, 1b
2:
.endm

.macro ZERO_RANGE_ADDR start, end
  la t0, \start
  la t1, \end

  bgeu t0, t1, 2f
1:
  REG_S x0, 0(t0)
  addi t0, t0, SZREG
  bltu t0, t1, 1b
2:
.endm

#endif /* __ASSEMBLER__ */

#include "asm-generic/asm.h"

// clang-format on

#endif
