constexpr uint32_t dEventMask = 0x01;
constexpr uint32_t iEventMask = 0x02;
constexpr uint32_t interruptMask = 0x04;

template <typename T> static uint16_t get_acc_ptr(const T &ptr) { return ptr; }

// Print the members of an array
template <typename T, size_t N>
static void printArrayMembers(const std::array<T, N> &arr) {
  for (size_t i = 0; i < N; ++i) {
    printf("  [%d] = %d,", (int)i, arr[i]);
  }
  cout << "\n";
}

template <size_t N>
static void printArrayMembers_fp_e8m15_t(const std::array<fp_e8m15_t, N> &arr) {
  for (size_t i = 0; i < N; ++i) {
    for (size_t j = 0; j < 3; j++) {
      printf("  arr[%d].data[%d] = %d,", (int)i, (int)j, arr[i].data[j]);
    }
  }
  cout << "\n";
}

static void
printActProgramMembers(const array<uint8_t, 5 * ACT_PROG_LEN> &arr) {
  for (size_t i = 0; i < arr.size(); i += 5) {
    printf("                 instruction[%d] = ", (int)(i / 5));
    printf("0x%02X%02X%02X%02X%02X ", arr[i], arr[i + 1], arr[i + 2],
           arr[i + 3], arr[i + 4]);
    cout << "\n";
  }
  cout << "\n";
}

inline void dump_gtoa_hlapi(const act_hlapi_t &hlapi_t) {
  /* Read the act_hlapi_t struct */
  act_hlapi_t hlapi = mem_read(&hlapi_t);
  cout << "================ GTOA_HLAPI ============================\n";
  // inputs at the lowest address
  act_hlapi_i_t hlapi_i = hlapi.i;
  cout << "================ i ============================\n";

  cout << ".common:\n";
  cout << "    .next: " << hlapi_i.common.next.get_ptr() << "\n";
  cout << "    .ctrl: " << hlapi_i.common.ctrl << "\n";
  cout << "        .devent:    " << (hlapi_i.common.ctrl & dEventMask) << "\n";
  cout << "        .ievent:    " << (hlapi_i.common.ctrl & iEventMask) << "\n";
  cout << "        .interrupt: " << (hlapi_i.common.ctrl & interruptMask)
       << "\n";
  cout << "    .id: " << hlapi_i.common.id << "\n";

  cout << ".bf: " << hlapi_i.bf << "\n";
  if (hlapi_i.bf == 1) {
#if defined(NPU_MLI_TAPI_V1)
    cout << ".u:\n";
    cout << "  .lut:\n";
    cout << "      .int_offs:  ";
    printArrayMembers(hlapi_i.u.lut.int_offs);
    cout << "      .int_deriv:  ";
    printArrayMembers(hlapi_i.u.lut.int_deriv);
    cout << "      .coef0:  ";
    printArrayMembers(hlapi_i.u.lut.coef0);
    cout << "      .coef1:  ";
    printArrayMembers(hlapi_i.u.lut.coef1);
    cout << "      .coef2:  ";
    printArrayMembers(hlapi_i.u.lut.coef2);
    cout << "      .shamt0:  ";
    printArrayMembers(hlapi_i.u.lut.shamt0);
    cout << "      .shamt1:  ";
    printArrayMembers(hlapi_i.u.lut.shamt1);
    cout << "      .lim:  ";
    printArrayMembers(hlapi_i.u.lut.lim);
    cout << "      .int_shamt:  ";
    printArrayMembers(hlapi_i.u.lut.int_shamt);
    cout << "============================================\n";
#elif defined(NPU_MLI_TAPI_V2)
    cout << ".u:\n";
    cout << "  .lut:\n";
    cout << "      .lin_offs:  ";
    printArrayMembers_fp_e8m15_t(hlapi_i.u.lut.lin_offs);
    cout << "      .lin_deriv:  ";
    printArrayMembers_fp_e8m15_t(hlapi_i.u.lut.lin_deriv);
    cout << "      .coeff0:  ";
    printArrayMembers_fp_e8m15_t(hlapi_i.u.lut.coeff0);
    cout << "      .coeff1:  ";
    printArrayMembers_fp_e8m15_t(hlapi_i.u.lut.coeff1);
    cout << "      .coeff2:  ";
    printArrayMembers_fp_e8m15_t(hlapi_i.u.lut.coeff2);
    cout << "\n";
    for (size_t i = 0; i < ACT_LUT_SIZE; ++i) {
      printf("  .limf[%d] = %d,", int(i), hlapi_i.u.lut.limf[i].data);
    }
    cout << "============================================\n";
#endif
  } else {
    cout << ".u:\n";
    cout << "  .op:\n";
    cout << "     .scl:  ";
    printArrayMembers(hlapi_i.u.op.scl);
    cout << "     .iter:  ";
    printArrayMembers(hlapi_i.u.op.iter);
    cout << "     .bnum:  " << hlapi_i.u.op.bnum << "\n";
    cout << "     .bptr:  " << hlapi_i.u.op.bptr.get_ptr() << "\n";
    cout << "     .act_prog:  \n";
    printActProgramMembers(hlapi_i.u.op.act_prog);
#if defined(NPU_MLI_TAPI_V1)
    cout << "     .ppad:  " << hlapi_i.u.op.ppad << "\n";
#elif defined(NPU_MLI_TAPI_V2)
    printArrayMembers(hlapi_i.u.op.ppad);
#endif
    cout << "     .cmaskn:  " << hlapi_i.u.op.cmaskn << "\n";
    cout << "     .padpos:  ";
    printArrayMembers(hlapi_i.u.op.padpos);
    cout << "     .padlim:  ";
    printArrayMembers(hlapi_i.u.op.padlim);
    cout << "     .pad_offs:  ";
    for (size_t i = 0; i < 6; ++i) {
      cout << " Element " << i << ": [" << hlapi_i.u.op.pad_offs[i][0] << ", "
           << hlapi_i.u.op.pad_offs[i][1] << "],    ";
    }
    cout << "\n";
    cout << "     .pad_stride:  " << hlapi_i.u.op.pad_stride << "\n";
    cout << "     .io_en:  " << hlapi_i.u.op.io_en << "\n";
    bool ifm0_en = (hlapi_i.u.op.io_en & ACT_IO_EN_FM0) != 0;
    bool ifm1_en = (hlapi_i.u.op.io_en & ACT_IO_EN_FM1) != 0;
    bool iac0_en = (hlapi_i.u.op.io_en & ACT_IO_EN_AC0) != 0;
    bool iac1_en = (hlapi_i.u.op.io_en & ACT_IO_EN_AC1) != 0;
    bool ofm_en = (hlapi_i.u.op.io_en & ACT_IO_EN_OFM) != 0;
    bool oac_en = (hlapi_i.u.op.io_en & ACT_IO_EN_OAC) != 0;
    cout << "     .bf:  " << hlapi_i.u.op.bf << "\n";
    cout << "        .in_dbl0: " << ((hlapi_i.u.op.bf >> 0) & 0x1) << "\n";
    cout << "        .in_pen0: " << ((hlapi_i.u.op.bf >> 1) & 0x1) << "\n";
    cout << "        .in_pmode: " << ((hlapi_i.u.op.bf >> 2) & 0x3) << "\n";
    cout << "        .pad0: " << ((hlapi_i.u.op.bf >> 4) & 0x1F) << "\n";
    cout << "        .in_dbl1: " << ((hlapi_i.u.op.bf >> 9) & 0x1) << "\n";
    cout << "        .pad1: " << ((hlapi_i.u.op.bf >> 10) & 0x7F) << "\n";
    cout << "        .out_satdbl: " << ((hlapi_i.u.op.bf >> 17) & 0x3) << "\n";
    cout << "        .pad2: " << ((hlapi_i.u.op.bf >> 19) & 0x3F) << "\n";
    cout << "        .acc_lay: " << ((hlapi_i.u.op.bf >> 25) & 0x1) << "\n";
    cout << "        .pad3: " << ((hlapi_i.u.op.bf >> 26) & 0x7F) << "\n";
#if defined(NPU_MLI_TAPI_V1)
    cout << "     .pad32:  " << hlapi_i.u.op.pad32 << "\n";
#endif
    cout << ".u:\n";
    cout << "  .op:\n";
    cout << "     .primary:  \n";
    if (iac0_en) {
      cout << "             .acc_agu:  \n";
      cout << "                     .ptr:  "
           << get_acc_ptr(hlapi_i.u.op.primary.acc_agu.ptr) << "\n";
      cout << "                     .offsets:  ";
      printArrayMembers(hlapi_i.u.op.primary.acc_agu.offsets);
      cout << "                     .iter:  ";
      printArrayMembers(hlapi_i.u.op.primary.acc_agu.iter);
    }
    if (ifm0_en) {
      cout << "             .fm_agu:  \n";
      cout << "                     .ptr:      "
           << hlapi_i.u.op.primary.fm_agu.ptr.get_ptr() << "\n";
      cout << "                     .buf.base: "
           << hlapi_i.u.op.primary.fm_agu.buf.base.get_ptr() << "\n";
      cout << "                     .buf.len:  "
           << hlapi_i.u.op.primary.fm_agu.buf.len << "\n";
      cout << "                     .stride:   "
           << hlapi_i.u.op.primary.fm_agu.stride << "\n";
      cout << "                     .offsets:  ";
      printArrayMembers(hlapi_i.u.op.primary.fm_agu.offsets);
      cout << "                     .iter:     ";
      printArrayMembers(hlapi_i.u.op.primary.fm_agu.iter);
    }
    cout << "     .secondary:  \n";
    if (iac1_en) {
      cout << "             .acc_agu:  \n";
      cout << "                     .ptr:      "
           << get_acc_ptr(hlapi_i.u.op.secondary.acc_agu.ptr) << "\n";
      cout << "                     .offsets:  ";
      printArrayMembers(hlapi_i.u.op.secondary.acc_agu.offsets);
      cout << "                     .iter:     ";
      printArrayMembers(hlapi_i.u.op.secondary.acc_agu.iter);
    }
    if (ifm1_en) {
      cout << "             .fm_agu:  \n";
      cout << "                     .ptr:      "
           << hlapi_i.u.op.secondary.fm_agu.ptr.get_ptr() << "\n";
      cout << "                     .buf.base: "
           << hlapi_i.u.op.secondary.fm_agu.buf.base.get_ptr() << "\n";
      cout << "                     .buf.len:  "
           << hlapi_i.u.op.secondary.fm_agu.buf.len << "\n";
      cout << "                     .stride:   "
           << hlapi_i.u.op.secondary.fm_agu.stride << "\n";
      cout << "                     .offsets:  ";
      printArrayMembers(hlapi_i.u.op.secondary.fm_agu.offsets);
      cout << "                     .iter:     ";
      printArrayMembers(hlapi_i.u.op.secondary.fm_agu.iter);
    }
    cout << "     .out:  \n";
    if (oac_en) {
      cout << "          .acc_agu:  \n";
      cout << "                  .ptr:      "
           << get_acc_ptr(hlapi_i.u.op.out.acc_agu.ptr) << "\n";
      cout << "                  .offsets:  ";
      printArrayMembers(hlapi_i.u.op.out.acc_agu.offsets);
      cout << "                  .iter:     ";
      printArrayMembers(hlapi_i.u.op.out.acc_agu.iter);
    }
    if (ofm_en) {
      cout << "          .fm:  \n";
      cout << "             .fm_agu:  \n";
      cout << "                     .ptr:      "
           << hlapi_i.u.op.out.fm.fm_agu.ptr.get_ptr() << "\n";
      cout << "                     .buf.base: "
           << hlapi_i.u.op.out.fm.fm_agu.buf.base.get_ptr() << "\n";
      cout << "                     .buf.len:  "
           << hlapi_i.u.op.out.fm.fm_agu.buf.len << "\n";
      cout << "                     .stride:   "
           << hlapi_i.u.op.out.fm.fm_agu.stride << "\n";
      cout << "                     .offsets:  ";
      printArrayMembers(hlapi_i.u.op.out.fm.fm_agu.offsets);
      cout << "                     .iter:     ";
      printArrayMembers(hlapi_i.u.op.out.fm.fm_agu.iter);
    }
    auto fldmode = (npu_act::act_pool_mode_t)(
        (hlapi_i.u.op.out.fm.pool.bf & ACT_BF_PL_MODE_MASK) >>
        ACT_BF_PL_MODE_START);
    if (fldmode != npu_act::pnone) {
      cout << "               .pool:  \n";
      cout << "                   .iter:     ";
      printArrayMembers(hlapi_i.u.op.out.fm.pool.iter);
      cout << "                   .st_base:      "
           << hlapi_i.u.op.out.fm.pool.st_base.get_ptr() << "\n";
      cout << "                   .bf:           "
           << hlapi_i.u.op.out.fm.pool.bf << "\n";
    }
    cout << "               .enable:  "
         << static_cast<int>(hlapi_i.u.op.out.fm.enable) << "\n";
    cout << "               .pad:     ";
    printArrayMembers(hlapi_i.u.op.out.fm.pad);
    cout << "============================================\n";
  }

  hlapi_io_t hlapi_io = hlapi.io;
  cout << "================ io ============================\n";
  cout << ".cycles: " << hlapi_io.cycles << "\n";
  cout << ".count:  " << hlapi_io.count << "\n";
  cout << "============================================\n";

  hlapi_o_t hlapi_o = hlapi.o;
  cout << "================ o ============================\n";
  cout << ".res:     " << hlapi_o.res << "\n";
  cout << ".status:  " << hlapi_o.status << "\n";
  cout << "============================================\n";
}
