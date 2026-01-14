#pragma once
#include <atomic>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <cstdio>
#include <string.h>
#include "npx_apis/npu_idma/tensor_utils.hpp"
#include "npx_apis/shared/common/tensor_api_impl/tensor_inline.hpp"
#include "npx_apis/utils/plic_utils.hpp"
#include "npx_apis/npu_conv/common/npu_conv_hlapi.hpp"
#include "npx_apis/tensor_api/tensor.hpp"
#include "npx_apis/tensor_api/tensor_conv.hpp"
#include "npx_apis/utils/cln_map.hpp"
#include "npx_apis/utils/npu_mem_map_define.hpp"
#include "npx_apis/utils/mem_bases.hpp"

using namespace tensor::v200;
using namespace npu;

ixpix_t ixpix_from_array(int8_t *data) {
  ixpix_t val;
  for (int i = 0; i < ISIZE; i++) {
    val[i] = data[i];
  }
  return val;
}

class Conv2d {
public:
  aoffset_t NI_RAW;
  aoffset_t NI;
  aoffset_t NO;
  shape<3> oshp;
  shape<3> fshp;
  shape<3> dshp;
  shape<3> sshp;
  shape<3> ppos;
  // plim is computed base on ppos
  shape<3> plim;

  // parameters to run-time
  conv_params_impl_shapes shps; // buffer shapes
  conv_params_impl_main rtpars; // main parameters

  conv_params_impl_coef<xbuffer_t> impl_cf_xb;
  conv_params_impl_pad<xbuffer_t> impl_pad_xb;
  impl_spec_container_t<xbuffer_t> l1buf_xb;
  acc_buf_impl_t<xbuffer_t> ab_xb;
  conv_params_impl_coef<buffer_t> impl_cf; // encoded coefficients
  conv_params_impl_pad<buffer_t> impl_pad; // encoded padding
  impl_spec_container_t<buffer_t> l1buf;   // input feature-map in VM
  acc_buf_impl_t<buffer_t> ab;             // output accumulator in AM

  conv_params_impl_coef<buffer_t> *impl_cf_csm; // encoded coefficients
  conv_params_impl_pad<buffer_t> *impl_pad_csm; // encoded padding
  impl_spec_container_t<buffer_t> *l1buf_csm;   // input feature-map in VM
  acc_buf_impl_t<buffer_t> *ab_csm;             // output accumulator

  Conv2d(aoffset_t ni, aoffset_t no, shape<2> num_output, aoffset_t num_filter,
         aoffset_t num_stride, aoffset_t num_dialate, aoffset_t num_padding)
      : NI_RAW(ni), NI(RDIV_UP(ni, ISIZE) * ISIZE), NO(no),
        oshp({num_output[0], num_output[1], 1}),
        fshp({num_filter, num_filter, 1}), dshp({num_dialate, num_dialate, 1}),
        sshp({num_stride, num_stride, 1}),
        ppos(
            {(aoffset_t)(-1 * num_padding), (aoffset_t)(-1 * num_padding), 0}) {
    aoffset_t plim_w = ppos[SPATIAL_W] +
                       (oshp[SPATIAL_W] - 1) * sshp[SPATIAL_W] +
                       (fshp[SPATIAL_W] - 1) * dshp[SPATIAL_W];
    aoffset_t plim_h = ppos[SPATIAL_H] +
                       (oshp[SPATIAL_H] - 1) * sshp[SPATIAL_H] +
                       (fshp[SPATIAL_H] - 1) * dshp[SPATIAL_H];
    plim = {plim_w, plim_h, 0};
  }

  Conv2d(aoffset_t ni, aoffset_t no, aoffset_t num_output, aoffset_t num_filter,
         aoffset_t num_stride, aoffset_t num_dialate, aoffset_t num_padding)
      : Conv2d(ni, no, {num_output, num_output}, num_filter, num_stride,
               num_dialate, num_padding) {}

  Conv2d(aoffset_t ni, aoffset_t no, shape<2> num_output)
      : Conv2d(ni, no, num_output, 1, 1, 1, 0) {}

  conv_rt gen_hlapi(uint64_t l1buf_addr, uint64_t impl_cf_addr, uint64_t impl_pad_addr, uint64_t output_am_addr) {
    conv_params<xbuffer_t> pars(
        1 /*GRP*/, NI /*NI*/, NO /*NO*/, oshp /*OSHP*/, fshp /*FSHP*/,
        sshp /*SSHP*/, dshp /*DSHP*/, plim /*PLIM*/, false /*UA*/, true /*KA*/,
        false /*FMDBL*/, false /*CFDBL*/, false /*CFZP*/);

    conv_params_impl_spec spc;
    pars.get_impl_params(spc);

    // TODO adaptive inn and onn
    spc.inn = 1;
    spc.onn = 1;
    pars.set_impl_params(spc);
    pars.get_shapes(shps);  // get the shapes of input/output tensors

    // print conv meta information
    printf("conv mode: %d\n", (int)spc.conv_mode);
    printf("ishp: %d,%d,%d,%d,%d\n", (int)shps.ishape[0], (int)shps.ishape[1],
            (int)shps.ishape[2], (int)shps.ishape[3], (int)shps.ishape[4]);
    printf("oshp: %d,%d,%d,%d,%d\n", (int)shps.oshape[0], (int)shps.oshape[1],
            (int)shps.oshape[2], (int)shps.oshape[3], (int)shps.oshape[4]);

    // init l1
    mem_alloc_t *xmalloc = new mem_alloc_t(xm_base, xm_size);
    l1buf_xb = impl_spec_container_t<xbuffer_t>(*xmalloc, shps.ishape);
    pars.init_l1(l1buf_xb);

    // write input image to l1buf(VM)
    mem_alloc_t l1buf_alloc(l1buf_addr, NPU_VM_SIZE);
    l1buf = impl_spec_container_t<buffer_t>(l1buf_alloc, shps.ishape);

    // write weights to impl_cf(VM)
    shps.cshape = shps.cshape * 2; // TODO original cshape is not enough
    mem_alloc_t impl_cf_alloc(impl_cf_addr, NPU_VM_SIZE);
    impl_cf = conv_params_impl_coef<buffer_t>(impl_cf_alloc, shps);

    // init padding with 0
    xbuffer_t<pix_t> pibuf;
    xmalloc->alloc(pibuf, 1 * NI * 1);
    tensor_t<pix_t, 2, xbuffer_t> pitns(pibuf, {(aoffset_t)1, (aoffset_t)NI});
    tensor_init_fixed<pix_t, 2, xbuffer_t>((pix_t)0, pitns);
    // encode padding and copy to impl_pad(VM)
    impl_pad_xb = conv_params_impl_pad<xbuffer_t>(*xmalloc, shps);
    mem_alloc_t impl_pad_alloc(impl_pad_addr, NPU_VM_SIZE);
    impl_pad = conv_params_impl_pad<buffer_t>(impl_pad_alloc, shps);
    pars.pad_enc(pitns, impl_pad_xb);
    deep_copy(impl_pad, impl_pad_xb);

    // ab_xb = acc_buf_impl_t<xbuffer_t>(*xmalloc, shps.oshape);
    mem_alloc_t *amalloc = new mem_alloc_t(output_am_addr, NPU_AM_SIZE);
    ab = acc_buf_impl_t<buffer_t>(*amalloc, shps.oshape);
    // deep_copy(ab, ab_xb);
    //  serialize run-time parameters
    pars.get_rt_params(rtpars);

    // copy vm data to xm for conv api
    xmalloc->alloc(impl_cf_csm);
    xmalloc->alloc(impl_pad_csm);
    xmalloc->alloc(l1buf_csm);
    xmalloc->alloc(ab_csm);

    mem_write(impl_cf_csm, impl_cf);
    mem_write(impl_pad_csm, impl_pad);
    mem_write(l1buf_csm, l1buf);
    mem_write(ab_csm, ab);
    
    // make conv_rt
    npu::ctrl_dma_regs<npu_conv::conv_hlapi_t> &rgs(
        *reinterpret_cast<npu::ctrl_dma_regs<npu_conv::conv_hlapi_t> *>(get_mmio_base_conv()));
    conv_rt_impl_spec *rt;
    xmalloc->alloc(rt);
    mem_write(&rt->mmio, &rgs);        // MMIO base address
    mem_write(&rt->ctrl, (uint32_t)(1|(1<<16)));  // raise event and interrupt at completion
    mem_write(&rt->id, (int32_t)0);

    conv_rt cv(rtpars);
    cv.set_impl_params(*rt);
    shape<3> padpos = ppos;
    shape<3> *padpos_csm;
    xmalloc->alloc(padpos_csm);
    mem_write(padpos_csm, padpos);
    // initialize tile parameters
    cv.init_tile_params(*padpos_csm, *impl_cf_csm, *impl_pad_csm);
    cv.set_input(*l1buf_csm);
    cv.set_output(*ab_csm);
    
    return cv;
  }
};

int verify(int32_t *acc, uint64_t output_am_addr, shape<5> oshp, shape<3> logical_oshp) {
  if (acc == NULL)
    return;
  // [C][D][W/VSIZE][H][onn/msb/lsb][VSIZE]
  // transpose to [D][H][W][onn/msb/lsb][C]
  mem_alloc_t amalloc(output_am_addr, NPU_AM_SIZE);
  acc_buf_impl_t<buffer_t> ab(amalloc, oshp);
  tensor_t<ixacc_t, 6, buffer_t> transposed_acc = ab.data.transpose({5, 1, 0, 3, 2, 4});
  tensor_iterator_t<ixacc_t, 6> otn(transposed_acc);

  int k = 0;
  int passed = 0; // 0 = passed
  do {
    ixacc_t real = otn.read();
    // choose valid w
    aoffset_t w = otn.get_index(2) + otn.get_index(3) * VSIZE;
    if (w < logical_oshp[SPATIAL_W]) {
      for (int x = 0; x < ISIZE; x++) {
        printf("cAcc.ok = %d npu = %d\n", (int)acc[k * ISIZE + x], (int)real[x]);
        if(0 != check(acc[k * ISIZE + x], (int32_t)real[x])){
          passed = -1;
        }
      }
    }
    k++;
  } while (otn.next());
  return passed;
}

void load_input(uint64_t vm_addr, shape<5> ishp, int8_t *viImg, int NI_RAW) {
    mem_alloc_t tmp_alloc(vm_addr, NPU_VM_SIZE);
    impl_spec_container_t<buffer_t> tmp_l1buf(tmp_alloc, ishp);
    
    tensor_iterator_t<ixpix_t, 5> iti(tmp_l1buf.data);
    ixpix_t tmp;
    for (int j = 0; j < ISIZE; j++) {
      tmp[j] = (pix_t)0;
    }

    int i = 0, k = 0;
    do {
      if (NI_RAW % ISIZE) {
        for (int j = 0; j < NI_RAW % ISIZE; j++) {
          tmp[j] = (pix_t)viImg[k++];
        }
        iti.write(tmp);
      } else {
        iti.write(ixpix_from_array(viImg + i * ISIZE));
      }
      i++;
    } while (iti.next());
}

void load_weights(uint64_t vm_addr, conv_params_impl_shapes shps, int8_t *coef_tran) {
    mem_alloc_t tmp_alloc(vm_addr, NPU_VM_SIZE);
    conv_params_impl_coef<buffer_t> tmp_impl_cf(tmp_alloc, shps);
    
    tensor_t<ixpix_t, 1, buffer_t> cftns(tmp_impl_cf.cbuf, {(aoffset_t)tmp_impl_cf.cbuf.get_size()});
    tensor_iterator_t<ixpix_t, 1, buffer_t> cft(cftns);
    int k = 0;
    do {
      cft.write(reinterpret_cast<ixpix_t *>(coef_tran)[k]);
      k++;
    } while (cft.next());
}

class MatMul : public Conv2d {
public:
  /*
  M: 图像的高度H
  K: 输入通道数Cin
  N: 输出通道数Cout
  batch和输入w都是1，卷积核1x1，输出w = 1，输出h = M
  */
  MatMul(aoffset_t M, aoffset_t N, aoffset_t K): 
    Conv2d(K, N, {1, M}, N, 1, 1, 0) {}
};


void matmul(int M, int K, int N, uint64_t left_mat_vm_addr, uint64_t right_mat_vm_addr, uint64_t pad_vm_addr, uint64_t output_am_addr) {
  MatMul matmul_inst(M, K, N);
  conv_rt cv = matmul_inst.gen_hlapi(left_mat_vm_addr, right_mat_vm_addr, pad_vm_addr, output_am_addr);
  
  npu::ctrl_dma_regs<npu_conv::conv_hlapi_t> &rgs(
      *reinterpret_cast<npu::ctrl_dma_regs<npu_conv::conv_hlapi_t> *>(get_mmio_base_conv()));
  // copy hlapi to dccm
  memcpy((void *)dm_base, &cv, sizeof(conv_rt));
  // use rt in dccm to trigger
  conv_rt * cv_dm = reinterpret_cast<conv_rt*>(dm_base);
  mmio_write(&rgs.int_enable, (uint32_t)0xffffffffU);
  cv_dm->prepare();
  cv_dm->execute();
  run_cycles(10);

  wait_for(InterruptIDs::CONV);
  mmio_write(&rgs.int_clear, (uint32_t)0xffffffffU);
  plic_clear(InterruptIDs::CONV);
}