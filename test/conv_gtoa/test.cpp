#include "lisa.h"
#include "npx_apis/tensor_api/tensor_dma.hpp"
#include "npx_apis/tensor_api/tensor_conv.hpp"
#include "npx_apis/npu_conv/common/npu_conv_hlapi.hpp"
#include "npx_apis/npu_act/common/npu_act_lib.hpp"
#include "npx_apis/tensor_api/tensor_gtoa.cpp"
#include "npx_apis/tensor_api/tensor_gtoa_prelu.hpp"
#include "npx_apis/tensor_api/tensor_gtoa_relu1.hpp"
#include "npx_apis/tensor_api/tensor_gtoa_relu6.hpp"
#include "npx_apis/tensor_api/tensor_gtoa_unary.hpp"
#include "npx_apis/tensor_api/tensor_gtoa_binary_mm.hpp"
#include "npx_apis/tensor_api/tensor_gtoa_binary_ms.hpp"
#include "npx_apis/tensor_api/tensor_gtoa_binary_mb.hpp"
#include "npx_apis/tensor_api/tensor_gtoa_plut.hpp"
#include "npx_apis/tensor_api/tensor_gtoa_lutini.hpp"
#include "npx_apis/tensor_api/tensor_gtoa_exp.hpp"
#include "npx_apis/tensor_api/tensor_gtoa_norm.hpp"
#include "npx_apis/tensor_api/tensor_gtoa_transpose.hpp"
using namespace tensor::v200;
using namespace npu;
#include "npx_apis/shared/common/tensor_api_impl/tensor_mem_alloc.hpp"
#include "npx_apis/utils/cln_map.hpp"
#include "npx_apis/utils/npu_mem_utils.hpp"
#include "npx_apis/utils/npu_mem_map_define.hpp"
#include "npx_apis/utils/plic_utils.hpp"
#include <fstream>


mem_alloc_t* xmalloc;
mem_alloc_t* vmalloc;
mem_alloc_t* amalloc;
mem_alloc_t* dmalloc;
mem_alloc_t* dummy_alloc;

// static ixpix_t viImg[] = {
//     #include "ref/viImg.mhex"
// };
// static vyixacc_t cAcc[] = {
//     #include "ref/cAcc.mhex"
// };
// static coef_t vCBA[] = {
//     #include "ref/vCBA.mhex"
// };

// int32_t cba_bias[]     = {
//     #include "ref/bpar/bias.mhex"
// };

// uint8_t cba_prescale[] = {
//     #include "ref/bpar/prescale.mhex"
// };

// int16_t cba_fractp[]   = {
//     #include "ref/bpar/fractp.mhex"
// };

// int16_t cba_fractn[]   = {
//     #include "ref/bpar/fractn.mhex"
// };

// uint8_t cba_shamtp[]   = {
//     #include "ref/bpar/shamtp.mhex"
// };

// uint8_t cba_shamtn[]   = {
//     #include "ref/bpar/shamtn.mhex"
// };

// int8_t cba_offset[]    = {
//     #include "ref/bpar/offset.mhex"
// };
// static ixpix_t voImg[] = {
//     #include "ref/voImg.mhex"
// };
// static ixpix_t coef_tran[] = {
//     #include "rtl/vCBA.mhex"
// };

ixpix_t * viImg = (ixpix_t *)(0x0 + xm_base);
vyixacc_t * cAcc = (vyixacc_t *)(0xbf40 + xm_base);
coef_t * vCBA = (coef_t *)(0xfb40 + xm_base);
int32_t * cba_bias = (int32_t *)(0x14340 + xm_base);
uint8_t *cba_prescale = (uint8_t *)(0x14400 + xm_base);
int16_t *cba_fractp = (int16_t *)(0x144c0 + xm_base);
int16_t *cba_fractn = (int16_t *)(0x14520 + xm_base);
uint8_t *cba_shamtp = (uint8_t *)(0x14580 + xm_base);
uint8_t *cba_shamtn = (uint8_t *)(0x145b0 + xm_base);
int8_t *cba_offset = (int8_t *)(0x145e0 + xm_base);
ixpix_t *voImg = (ixpix_t *)(0x14610 + xm_base);
ixpix_t *coef_tran = (ixpix_t *)(0x25410 + xm_base);
ixpix_t *acc = (ixpix_t *)(0x2a510 + xm_base);
ixpix_t *offline_vm_out = (ixpix_t *)(0x60000 + vm_base);

class test_program{
public:
  inline test_program() {
    irqflag = false;
  }
  virtual void irq() {
    irqflag = true;
  }
  // parameters to run-time
  
  gtoa_params_impl_main       rtgtoa_pars;     // main parameters
  gtoa_act_params_impl_shapes gtoa_shps;
  gtoa_params_impl_pchan<buffer_t>      pchan;      // per channel parameters encoded in VM
  gtoa_params_impl_pchan<buffer_t>*     pchan_xm;      // per channel parameters encoded in VM
  gtoa_params_impl_pchan<xbuffer_t>     pchan_xb;      // per channel parameters encoded in VM
  gtoa_params_impl_pchan<buffer_t>      pchanl1;      // per channel parameters encoded in VM
  gtoa_params_impl_pchan<xbuffer_t>     pchanl1_xb;      // per channel parameters encoded in VM
  acc_buf_impl_t<buffer_t>              ain;        // input accumulator in AM
  impl_spec_container_t<buffer_t>       l1buf;      // output feature-map in VM
  acc_buf_impl_t<buffer_t>*             ain_xm;
  impl_spec_container_t<buffer_t>*      l1buf_xm;
  acc_buf_impl_t<xbuffer_t>             ain_xb;
  impl_spec_container_t<xbuffer_t>      l1buf_xb;

  conv_params_impl_shapes           shps;           // buffer shapes
  conv_params_impl_main             rtpars;         // main parameters
  conv_params_impl_coef<buffer_t>   impl_cf;        // encoded coefficients
  conv_params_impl_pad<buffer_t>    impl_pad;       // encoded padding
  impl_spec_container_t<buffer_t>   impl_l1buf;          // input feature-map in VM
  acc_buf_impl_t<buffer_t>          ab;             // output accumulator in AM
  conv_params_impl_coef<xbuffer_t>  impl_cf_xb;        // encoded coefficients
  conv_params_impl_pad<xbuffer_t>   impl_pad_xb;       // encoded padding
  impl_spec_container_t<xbuffer_t>  impl_l1buf_xb;          // input feature-map in VM
  acc_buf_impl_t<xbuffer_t>         ab_xb;             // output accumulator in AM
  conv_params_impl_coef<buffer_t>   impl_cfl1;        // encoded coefficients
  conv_params_impl_pad<buffer_t>    impl_padl1;       // encoded padding
  conv_params_impl_coef<xbuffer_t>  impl_cfl1_xb;        // encoded coefficients
  conv_params_impl_pad<xbuffer_t>   impl_padl1_xb;       // encoded padding
  conv_params_impl_coef<buffer_t>*  impl_cf_csm;    // encoded coefficients
  conv_params_impl_pad<buffer_t>*   impl_pad_csm;   // encoded padding
  impl_spec_container_t<buffer_t>*  impl_l1buf_csm;      // input feature-map in VM
  acc_buf_impl_t<buffer_t>*         ab_csm;         // output accumulator

   void aot_compile() {
    conv_params<xbuffer_t> pars(1/*GRP*/,
        576/*NI*/,
        16/*NO*/,
        {16,5,1}/*OSHP*/,
        {2,1,1}/*FSHP*/,
        {1,1,1}/*SSHP*/,
        {1,1,1}/*DSHP*/,
        {15,4,191}/*PLIM*/,
        false/*UA*/,
        false/*KA*/,
        false/*FMDBL*/,
        false/*CFDBL*/,
        false/*CFPZ*/);
    conv_params_impl_spec spc;
    pars.get_impl_params(spc);
    spc = { conv_mode_1x1i32o16,
           1,/*inn*/
           1,/*onn*/
           coef_mode_compressed,/*cf_mode*/
           false/*cf_4b*/};
    
    pars.set_impl_params(spc);
    // get the shapes of input/output tensors
    pars.get_shapes(shps);
        impl_l1buf_xb = impl_spec_container_t<xbuffer_t>(*dummy_alloc,shps.ishape);
    impl_l1buf    = impl_spec_container_t<buffer_t>(*vmalloc,shps.ishape);
    pars.init_l1(impl_l1buf_xb);
    tensor_iterator_t<ixpix_t,5,xbuffer_t> iti(impl_l1buf_xb.data);
    int i = 0;
    do {
        iti.write(viImg[i]);
        i++;
    } while(iti.next());
    xbuffer_t<pix_t> pibuf;
    dummy_alloc->alloc(pibuf,1*576*1);
    tensor_t<pix_t,2,xbuffer_t> pitns(pibuf,{(aoffset_t)1,(aoffset_t)576});
    tensor_iterator_t<pix_t,2,xbuffer_t> pti(pitns);
    impl_pad_xb = conv_params_impl_pad<xbuffer_t>(*dummy_alloc, shps);
    impl_pad = conv_params_impl_pad<buffer_t>(*vmalloc, shps);
    pars.pad_enc(pitns, impl_pad_xb);
    impl_cf_xb = conv_params_impl_coef<xbuffer_t>(*dummy_alloc, shps);
    impl_cf = conv_params_impl_coef<buffer_t>(*vmalloc, impl_cf_xb.get_size());
    // #ifndef RTL_FAST_SIM
    // xbuffer_t<coef_t>   cibuf;
    // dummy_alloc->alloc(cibuf,1*192*2*1*1*48*1);
    // tensor_t<coef_t,7,xbuffer_t> citns(cibuf,{1,576,2,1,1,16,1});
    // tensor_iterator_t<coef_t,7,xbuffer_t> cit(citns);
    // int k = 0;
    // do {
    //    cit.write(vCBA[k]);
    //    k++;
    // } while(cit.next());
    // xbuffer_t<coef_t> czbuf;
    // dummy_alloc->alloc(czbuf,73728);
    // pars.coef_enc(citns, impl_cf_xb, czbuf);
    // #endif
    deep_copy(impl_cf, impl_cf_xb);
    tensor_t<ixpix_t,1,buffer_t> cftns(impl_cf.cbuf,{(aoffset_t)impl_cf.cbuf.get_size()});
    tensor_iterator_t<ixpix_t,1,buffer_t> cft(cftns);
    // #ifdef RTL_FAST_SIM
    //Fast initilization with the same coefficients(generared by SC) for RTL simulation
    //TODO: next step is VM memory backdoor initilization 
    int k = 0;
    do {
       cft.write(coef_tran[k]);
       k++;
    }while(cft.next());
    // #endif
    
    ab_xb = acc_buf_impl_t<xbuffer_t>(*dummy_alloc, shps.oshape);
    tensor_t<vyixacc_t,5,xbuffer_t> ab_xb_data(ab_xb.data);
    tensor_iterator_t<vyixacc_t,5,xbuffer_t> otn(ab_xb_data);
    do {
        otn.write(cAcc[(otn.get_index(0)+1*1*otn.get_index(2)+1*2*otn.get_index(1)+1*2*5*otn.get_index(4))]);
    } while(otn.next());    // serialize run-time parameters
    pars.get_rt_params(rtpars);
    gtoa_prelu_params<xbuffer_t> gtoa_pars(
    16/*NO*/,
    {16,5,1}/*OSHP*/,
    {1,1,1}/*OSTR*/,
    0/*ACCDBL*/,
    1/*FMODBL*/,
    true/*INASTR*/);

    gtoa_act_params_impl_spec igtoa_pars;
    igtoa_pars.onn = 1/*ONN*/;
    gtoa_pars.set_impl_params(igtoa_pars);
    gtoa_pars.get_shapes(gtoa_shps);

    ain_xb = acc_buf_impl_t<xbuffer_t>(*dummy_alloc, gtoa_shps.ishape);
    l1buf_xb = impl_spec_container_t<xbuffer_t>(*dummy_alloc,gtoa_shps.oshape);
    gtoa_pars.init_l1(l1buf_xb);

    xbuffer_t<prescale_t>     pbuf;        // per channel 2b+6b prescale for scaling down wide accumulators
    xbuffer_t<int32_t>        bbuf;        // per channel bias [Cout]
    xbuffer_t<int16_t>        psbuf;       // per channel positive scaling factor [Cout]
    xbuffer_t<int16_t>        nsbuf;       // per channel negative scaling factor [Cout]
    xbuffer_t<uint8_t>        phbuf;       // per channel positive shift right amount [Cout]
    xbuffer_t<uint8_t>        nhbuf;       // per channel negative shift right amount [Cout]
    xbuffer_t<int8_t>         asbuf;       // per channel output quantization offset [Cout]
    tensor_t<prescale_t,1,xbuffer_t>   prescale;    // per channel 2b+6b prescale for scaling down wide accumulators
    tensor_t<int32_t,1,xbuffer_t>      bias;        // per channel bias [Cout]
    tensor_t<int16_t,1,xbuffer_t>      posscale;    // per channel positive scaling factor [Cout]
    tensor_t<int16_t,1,xbuffer_t>      negscale;    // per channel negative scaling factor [Cout]
    tensor_t<uint8_t,1,xbuffer_t>      posshift;    // per channel positive shift right amount [Cout]
    tensor_t<uint8_t,1,xbuffer_t>      negshift;    // per channel negative shift right amount [Cout]
    tensor_t<int8_t,1,xbuffer_t>       asymm;       // per channel output quantization offset [Cout]
    dummy_alloc->alloc(pbuf, {16/*NO*/});
    dummy_alloc->alloc(bbuf, {16/*NO*/});
    dummy_alloc->alloc(psbuf, {16/*NO*/});
    dummy_alloc->alloc(nsbuf, {16/*NO*/});
    dummy_alloc->alloc(phbuf, {16/*NO*/});
    dummy_alloc->alloc(nhbuf, {16/*NO*/});
    dummy_alloc->alloc(asbuf, {16/*NO*/});
    prescale = tensor_t<prescale_t,1,xbuffer_t>(pbuf, {16/*NO*/});
    bias     = tensor_t<int32_t,1,xbuffer_t>(bbuf, {16/*NO*/});
    posscale = tensor_t<int16_t,1,xbuffer_t>(psbuf, {16/*NO*/});
    negscale = tensor_t<int16_t,1,xbuffer_t>(nsbuf, {16/*NO*/});
    posshift = tensor_t<uint8_t,1,xbuffer_t>(phbuf, {16/*NO*/});
    negshift = tensor_t<uint8_t,1,xbuffer_t>(nhbuf, {16/*NO*/});
    asymm    = tensor_t<int8_t,1,xbuffer_t>(asbuf, {16/*NO*/});
    // set_mem_backdoor(1,0);
    tensor_iterator_t<prescale_t,1,xbuffer_t> piti(prescale);
    int prescale_count = 0;
    do {
        piti.write(fp_ue6m2_t(cba_prescale[prescale_count]));
        prescale_count++;
    } while (piti.next());
    tensor_iterator_t<int32_t,1,xbuffer_t> biti(bias);
    int bias_count = 0;
    do {
        biti.write(cba_bias[bias_count]);
        bias_count++;
    } while (biti.next());
    tensor_iterator_t<int16_t,1,xbuffer_t> psiti(posscale);
    int fractp_count = 0;
    do {
        psiti.write(cba_fractp[fractp_count]);
        fractp_count++;
    } while (psiti.next());
    tensor_iterator_t<int16_t,1,xbuffer_t> nsiti(negscale);
    int fractn_count = 0;
    do {
        nsiti.write(cba_fractn[fractn_count]);
        fractn_count++;
    } while (nsiti.next());
    tensor_iterator_t<uint8_t,1,xbuffer_t> phiti(posshift);
    int shamtp_count = 0;
    do {
        phiti.write(cba_shamtp[shamtp_count]);
        shamtp_count++;
    } while (phiti.next());
    tensor_iterator_t<uint8_t,1,xbuffer_t> nhiti(negshift);
    int shamtn_count = 0;
    do {
        nhiti.write(cba_shamtn[shamtn_count]);
        shamtn_count++;
    } while (nhiti.next());
    tensor_iterator_t<int8_t,1,xbuffer_t> asiti(asymm);
    int offset_count = 0;
    do {
        asiti.write(cba_offset[offset_count]);
        offset_count++;
    } while (asiti.next());
    // set_mem_backdoor(0,0);

    pchan = gtoa_params_impl_pchan<buffer_t>(*xmalloc, gtoa_shps);
    pchan_xb = gtoa_params_impl_pchan<xbuffer_t>(*dummy_alloc, gtoa_shps);
    gtoa_pars.param_enc(bias,        // per channel bias [Cout]
        posscale,    // per channel positive scaling factor [Cout]
        negscale,    // per channel negative scaling factor [Cout]
        posshift,    // per channel positive shift right amount [Cout]
        negshift,    // per channel negative shift right amount [Cout]
        pchan_xb        // output encoded parameters
    );

    gtoa_pars.get_rt_params(rtgtoa_pars);
  }

  void prepare_operands() {
    ab = acc_buf_impl_t<buffer_t>(*amalloc, shps.oshape);
    pchan = gtoa_params_impl_pchan<buffer_t>(*vmalloc, gtoa_shps);
    ain = acc_buf_impl_t<buffer_t>(*amalloc, gtoa_shps.ishape);
    l1buf = impl_spec_container_t<buffer_t>(*vmalloc, gtoa_shps.oshape);
    tensor_iterator_t<ixpix_t,5,xbuffer_t> otnsiti(l1buf_xb.data);
    int otns_count = 0;
    // set_mem_backdoor(1,0);
    do {
        otnsiti.write(voImg[otns_count]);
        otns_count++;
    } while(otnsiti.next());
    // set_mem_backdoor(0,0);
    xmalloc->alloc(impl_cf_csm);
    xmalloc->alloc(impl_pad_csm);
    xmalloc->alloc(impl_l1buf_csm);
    deep_copy(impl_l1buf, impl_l1buf_xb);
    deep_copy(impl_pad, impl_pad_xb);
    mem_write(impl_cf_csm, impl_cf);
    mem_write(impl_pad_csm, impl_pad);
    mem_write(impl_l1buf_csm, impl_l1buf);
    deep_copy(ab, ab_xb);
    xmalloc->alloc(ab_csm);
    mem_write(ab_csm, ab);
        
    xmalloc->alloc(pchan_xm);
    deep_copy(pchan, pchan_xb);
    mem_write(pchan_xm, pchan);
    xmalloc->alloc(ain_xm);
    deep_copy(ain, ain_xb);
    mem_write(ain_xm, ain);
    xmalloc->alloc(l1buf_xm);
    deep_copy(l1buf, l1buf_xb);
    mem_write(l1buf_xm, l1buf);

  }

  void run_time() {
    // run-time execution
    npu::ctrl_dma_regs<npu_conv::conv_hlapi_t>&   rgs(*reinterpret_cast<npu::ctrl_dma_regs<npu_conv::conv_hlapi_t>*>(get_mmio_base_conv()));
    ctrl_dma_regs<npu_dma::act_hlapi_t>&  activ_rgs(*reinterpret_cast<ctrl_dma_regs<npu_dma::act_hlapi_t>  *>(get_mmio_base_act()));
    conv_rt& cv(*create(*dmalloc, rtpars));
    conv_rt_impl_spec* rt;
    xmalloc->alloc(rt);
    mem_write(&rt->mmio, &rgs);  // MMIO base address
    mem_write(&rt->ctrl, (uint32_t)0x101);     // raise event at completion
    cv.set_impl_params(*rt);
    shape<3> padpos = {0,0,0};
    shape<3>* padpos_csm;
    xmalloc->alloc(padpos_csm);
    mem_write(padpos_csm, padpos);
    // initialize tile parameters
    cv.init_tile_params(*padpos_csm, *impl_cf_csm, *impl_pad_csm);
    cv.set_input(*impl_l1buf_csm);
    cv.set_output(*ab_csm);
    mmio_write(&rgs.int_enable, (uint32_t)0xffffffff);
    cv.prepare();

    gtoa_rt& act_rt(*create(*dmalloc, rtgtoa_pars));
    gtoa_rt_impl_spec* rtp;
    xmalloc->alloc(rtp);
    mem_write(&rtp->mmio, &activ_rgs);
    mem_write(&rtp->ctrl, (uint32_t)0x101);
    act_rt.set_impl_params(*rtp);
    act_rt.init_tile_params(*pchan_xm);
    act_rt.set_output(*l1buf_xm);
    mmio_write(&activ_rgs.int_enable, (uint32_t)0xffffffff);
    act_rt.prepare();

    cv.execute();
    act_rt.execute();
    wait_for(InterruptIDs::CONV);
    wait_for(InterruptIDs::GTOA);
    mmio_write(&rgs.int_clear, (uint32_t)0xffffffffU);
    plic_clear(InterruptIDs::CONV);
    plic_clear(InterruptIDs::GTOA);

    #ifndef RTL_ARC
    int voimg_count = 0;
    // set_mem_backdoor(1,0);
    do {
        voImg[voimg_count] = voiti.read();
        voimg_count++;
    } while(voiti.next());
    // set_mem_backdoor(0,0);
    #endif

}

    void check() {
        bool passed = true;
        tensor_iterator_t<ixpix_t,5> otn(l1buf.data);
        int k = 0;
        do{
            ixpix_t real = otn.read(); 
            ixpix_t ref  = voImg[k++];
            offline_vm_out[k - 1] = real;
            for(int x = 0; x < 16; x++){
                if(k < 10)
                    printf("k = %d x = %d ref = %x npu = %x\n", k, x, (char)ref[x], (char)real[x]);
                if((char)ref[x] != (char)real[x])
                    passed = false;
            }
            if(!passed)
                break;
        } while(otn.next());
        if(passed)
            printf("Check passed\n");
        else
            printf("Check failed\n");
    }

  void exec() {
#ifdef NPU_MEM_ECC
     uint32_t sfty_erp_ctrl_addr;
     sfty_erp_ctrl_addr = LOCAL_PERI_BASE + L1_SFTY_MMIO_OFFSET + 0x00000;
     vm_am_mem_init((uint32_t *)sfty_erp_ctrl_addr);
#endif
    vmalloc = new mem_alloc_t((uint64_t)vm_base, 0x80000);
    amalloc = new mem_alloc_t((uint64_t)am_base, 0x20000);
    dmalloc = new mem_alloc_t((uint64_t)dm_base, 0x80000);
    xmalloc = new mem_alloc_t((uint64_t)0x17000000, 0x3000000); // xm_base = 0x10000000
    dummy_alloc = new mem_alloc_t((uint64_t)0x1a000000, 0x3000000);


    aot_compile();
    prepare_operands();
    run_time();
    check();
  }

private:
  bool irqflag;
};



int main(){
    printf("enable PLIC\n");
    enable_plic();
    test_program *prg = new test_program;
    prg->exec();
}