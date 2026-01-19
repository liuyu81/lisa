/**
 * Copyright 2026 WuXi Esiontech Co., LTD. All Rights Reserved.
 *
 * Files may be governed under different licenses. Please review
 * individual file for details.
 */

STACK_SIZE = 0x2000;
HEAP_SIZE  = 0x08000000;

ENTRY(_start)

MEMORY {
    RAM (airwx): ORIGIN = 0x0, LENGTH = 0x10000000
}

PHDRS {
    text_init PT_LOAD;
    text      PT_LOAD;
    rodata    PT_LOAD;
    data      PT_LOAD;
    bss       PT_LOAD;
    stack     PT_LOAD;
}

SECTIONS {
    .text.init : {
        KEEP(*(.text.init.entry))
        *(.text.init .text.init.*)
    } >RAM :text_init

    .text : ALIGN(64) {
        *(.text.unlikely .text.unlikely.*)
        *(.text.startup .text.startup.*)
        *(.text .text.*)
        *(.gnu.linkonce.t*)
        . = ALIGN(64);
    } >RAM :text

    PROVIDE(__text_start = ADDR(.text));
    PROVIDE(__text_end = ADDR(.text) + SIZEOF(.text));

    .rodata(READONLY) : ALIGN(64) {
        *(.rdata* .rodata*)
        *(.gnu.linkonce.r*)
        . = ALIGN(8);
        *(.srodata.cst16)
        *(.srodata.cst8)
        *(.srodata.cst4)
        *(.srodata.cst2)
        *(.srodata*)

        . = ALIGN(8);

        PROVIDE_HIDDEN(__init_array_start = .);
        KEEP(*(SORT_BY_INIT_PRIORITY(.init_array.*) SORT_BY_INIT_PRIORITY(.ctors.*)))
        KEEP(*(.init_array EXCLUDE_FILE(*crtbegin.o *crtbegin?.o *crtend.o *crtend?.o) .ctors))
        PROVIDE_HIDDEN(__init_array_end = .);

        . = ALIGN(8);

        PROVIDE_HIDDEN(__fini_array_start = .);
        KEEP(*(SORT_BY_INIT_PRIORITY(.fini_array.*) SORT_BY_INIT_PRIORITY(.dtors.*)))
        KEEP(*(.fini_array EXCLUDE_FILE(*crtend.o *crtbegin?.o *crtend.o *crtend?.o) .dtors))
        PROVIDE_HIDDEN(__fini_array_end = .);
    } >RAM :rodata

    .data : ALIGN(8) {
        *(.data.init .data.init.*)
        . = ALIGN(8);

        *(.data .data.*)
        *(.gnu.linkonce.d.*)

        . = ALIGN(8);

        /* locate gp register, for linker relaxation, TODO(recalculate) */
        PROVIDE(__global_pointer$ = . + 0x400);

        *(.sdata .sdata.* .sdata2.*)
        *(.gnu.linkonce.s .gnu.linkonce.s.*)
        . = ALIGN(8);
    } >RAM :data
    PROVIDE(__data_start = ADDR(.data));
    PROVIDE(__data_end = ADDR(.data) + SIZEOF(.data));

    .bss (NOLOAD) : ALIGN(8) {
        *(.sbss .sbss.*)
        *(.gnu.linkonce.sb.*)
        *(.bss .bss.*)
        *(.gnu.linkonce.b.*)
        *(COMMON)
        . = ALIGN(8);
    } >RAM :data
    PROVIDE(__bss_start = ADDR(.bss));
    PROVIDE(__bss_end = ADDR(.bss) + SIZEOF(.bss));

    __stack_size = STACK_SIZE;
    ASSERT((__stack_size & 15) == 0, "__stack_size must be 16 Bytes aligned.")

    .stack (NOLOAD) : ALIGN(64) {
        __stack_start = .;
        . += __stack_size;
        . = ALIGN(64);
        __stack_end = .;
    } >RAM :stack
    PROVIDE(__stack_size = __stack_size);
    PROVIDE(__stack_start = __stack_start);
    PROVIDE(__stack_end = __stack_end);

    PROVIDE(__stack_bottom = __stack_start);
    PROVIDE(__stack_top = __stack_end);
    PROVIDE(_sp = __stack_end);

    ASSERT(_sp <= ORIGIN(RAM) + LENGTH(RAM),
        "Stack overflow, check your code or stack configuration")

    . = __stack_end;
    . = ALIGN(64);
    __heap_size = HEAP_SIZE;
    __heap_size = ALIGN(64);

    __heap_start = .;
    . += __heap_size;
    __heap_end = .;

    PROVIDE(__heap_start = __heap_start);
    PROVIDE(__heap_end = __heap_end);

    /DISCARD/ : {
        *(.gcc_except_table*)
        *(.eh_frame .eh_frame.*)
        *(.dynstr*)
        *(.dynamic*)
        *(.interp*)
    }
}
