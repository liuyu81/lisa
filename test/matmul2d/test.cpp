#include "../conv_gtoa/test.cpp"
#if 0
#include "lisa.h"
#include "npx_apis/tensor_api/tensor_dma.hpp"
#include "npx_apis/tensor_api/tensor_conv.hpp"
#include "npx_apis/npu_conv/common/npu_conv_hlapi.hpp"
#include "npx_apis/npu_act/common/npu_act_lib.hpp"
#include "npx_apis/tensor_api/tensor_gtoa.cpp"
#include "npx_apis/tensor_api/tensor_gtoa_prelu.hpp"
#include "npx_apis/shared/common/tensor_api_impl/tensor_mem_alloc.hpp"
#include "npx_apis/utils/plic_utils.hpp"

using namespace tensor::v200;
using namespace npu;

constexpr int M = 48;
constexpr int K = 32;
constexpr int N = 64;

mem_alloc_t* xmalloc;
mem_alloc_t* vmalloc;
mem_alloc_t* amalloc;
mem_alloc_t* dmalloc;
mem_alloc_t* dummy_alloc;

ixpix_t* left_mat_vec  = reinterpret_cast<ixpix_t*>(vm_base + 0x000);
ixpix_t* right_mat_vec = reinterpret_cast<ixpix_t*>(vm_base + 0x600);

class test_program {
public:
    conv_params_impl_shapes            conv_shps;
    conv_params_impl_main              conv_rtpars;
    conv_params_impl_coef<xbuffer_t>   impl_cf_xb;
    conv_params_impl_pad<xbuffer_t>    impl_pad_xb;
    conv_params_impl_coef<buffer_t>    impl_cf;
    conv_params_impl_pad<buffer_t>     impl_pad;
    impl_spec_container_t<xbuffer_t>   impl_l1buf_xb;
    impl_spec_container_t<buffer_t>    impl_l1buf;
    acc_buf_impl_t<xbuffer_t>          ab_xb;
    acc_buf_impl_t<buffer_t>           ab;
    conv_params_impl_coef<buffer_t>*   impl_cf_csm;
    conv_params_impl_pad<buffer_t>*    impl_pad_csm;
    impl_spec_container_t<buffer_t>*   impl_l1buf_csm;
    acc_buf_impl_t<buffer_t>*          ab_csm;
    impl_spec_container_t<buffer_t>    vm_right_reserve;

    gtoa_params_impl_main                    gtoa_rtpars;
    gtoa_act_params_impl_shapes              gtoa_shps;
    gtoa_params_impl_pchan<xbuffer_t>        pchan_xb;
    gtoa_params_impl_pchan<buffer_t>         pchan;
    gtoa_params_impl_pchan<buffer_t>*        pchan_xm;
    impl_spec_container_t<xbuffer_t>         l1buf_xb;
    impl_spec_container_t<buffer_t>          l1buf;
    impl_spec_container_t<buffer_t>*         l1buf_xm;

    void aot_compile() {
        conv_params<xbuffer_t> pars(
            1,               // GRP
            K,               // NI
            N,               // NO
            {M, 1, 1},       // OSHP
            {1, 1, 1},       // FSHP
            {1, 1, 1},       // SSHP
            {1, 1, 1},       // DSHP
            {M - 1, 0, 0},   // PLIM
            false,           // UA
            false,           // KA
            false,           // FMDBL
            false,           // CFDBL
            false            // CFZP
        );

        conv_params_impl_spec spc;
        pars.get_impl_params(spc);
        spc = {
            conv_mode_1x1i32o16,
            1,                  // INN
            1,                  // ONN
            coef_mode_compressed,
            false               // cf_4b
        };
        pars.set_impl_params(spc);

        pars.get_shapes(conv_shps);

        impl_l1buf_xb = impl_spec_container_t<xbuffer_t>(*dummy_alloc, conv_shps.ishape);
        impl_l1buf    = impl_spec_container_t<buffer_t>(*vmalloc, conv_shps.ishape);
        pars.init_l1(impl_l1buf_xb);

        xbuffer_t<pix_t> fibuf;
        dummy_alloc->alloc(fibuf, M * K);
        tensor_t<pix_t,4,xbuffer_t> fitns(fibuf, {(aoffset_t)K, (aoffset_t)M, (aoffset_t)1, (aoffset_t)1});
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < K; ++k) {
                fitns.write({(aoffset_t)k, (aoffset_t)m, (aoffset_t)0, (aoffset_t)0},
                                     reinterpret_cast<pix_t*>(left_mat_vec)[m * K + k]);
            }
        }
        convertto(impl_l1buf_xb, fitns);

        xbuffer_t<coef_t> cibuf;
        dummy_alloc->alloc(cibuf, K * N);
        tensor_t<coef_t,7,xbuffer_t> citns(cibuf,
            {(aoffset_t)1, (aoffset_t)K, (aoffset_t)1, (aoffset_t)1, (aoffset_t)1, (aoffset_t)N, (aoffset_t)1});
        for (int n = 0; n < N; ++n) {
            for (int k = 0; k < K; ++k) {
                citns.write({(aoffset_t)0, (aoffset_t)k, (aoffset_t)0, (aoffset_t)0, (aoffset_t)0, (aoffset_t)n, (aoffset_t)0},
                                        reinterpret_cast<coef_t*>(right_mat_vec)[k * N + n]);
            }
        }

        impl_cf_xb = conv_params_impl_coef<xbuffer_t>(*dummy_alloc, conv_shps);
        impl_cf    = conv_params_impl_coef<buffer_t>(*xmalloc, conv_shps);
        xbuffer_t<coef_t> tbuf;
        dummy_alloc->alloc(tbuf, 4 * 1024 * 1024);
        pars.coef_enc(citns, impl_cf_xb, tbuf);

        xbuffer_t<pix_t> pibuf;
        dummy_alloc->alloc(pibuf, K);
        tensor_t<pix_t,2,xbuffer_t> pitns(pibuf, {(aoffset_t)1, (aoffset_t)K});
        tensor_iterator_t<pix_t,2,xbuffer_t> pinit(pitns);
        do { pinit.write((pix_t)0); } while (pinit.next());

        impl_pad_xb = conv_params_impl_pad<xbuffer_t>(*dummy_alloc, conv_shps);
        impl_pad    = conv_params_impl_pad<buffer_t>(*xmalloc, conv_shps);
        pars.pad_enc(pitns, impl_pad_xb);

        ab_xb = acc_buf_impl_t<xbuffer_t>(*dummy_alloc, conv_shps.oshape);
        ab    = acc_buf_impl_t<buffer_t>(*amalloc, conv_shps.oshape);

        pars.get_rt_params(conv_rtpars);

        gtoa_prelu_params<xbuffer_t> gtoa_pars(
            N,
            {M, 1, 1},
            {1, 1, 1},
            false,  // ACCDBL
            true,   // FMODBL
            true    // INASTR
        );

        gtoa_act_params_impl_spec igtoa_pars;
        igtoa_pars.onn = 1;
        gtoa_pars.set_impl_params(igtoa_pars);
        gtoa_pars.get_shapes(gtoa_shps);

        l1buf_xb = impl_spec_container_t<xbuffer_t>(*dummy_alloc, gtoa_shps.oshape);
        gtoa_pars.init_l1(l1buf_xb);

        xbuffer_t<int32_t> bbuf;
        xbuffer_t<int16_t> psbuf;
        xbuffer_t<int16_t> nsbuf;
        xbuffer_t<uint8_t> phbuf;
        xbuffer_t<uint8_t> nhbuf;
        xbuffer_t<int8_t>  asbuf;
        dummy_alloc->alloc(bbuf,  {N});
        dummy_alloc->alloc(psbuf, {N});
        dummy_alloc->alloc(nsbuf, {N});
        dummy_alloc->alloc(phbuf, {N});
        dummy_alloc->alloc(nhbuf, {N});
        dummy_alloc->alloc(asbuf, {N});

        auto bias     = tensor_t<int32_t,1,xbuffer_t>(bbuf,  {N});
        auto posscale = tensor_t<int16_t,1,xbuffer_t>(psbuf, {N});
        auto negscale = tensor_t<int16_t,1,xbuffer_t>(nsbuf, {N});
        auto posshift = tensor_t<uint8_t,1,xbuffer_t>(phbuf, {N});
        auto negshift = tensor_t<uint8_t,1,xbuffer_t>(nhbuf, {N});
        auto asymm    = tensor_t<int8_t,1,xbuffer_t>(asbuf, {N});

        tensor_iterator_t<int32_t,1,xbuffer_t> iti0(bias);
        do { iti0.write(0); } while (iti0.next());
        tensor_iterator_t<int16_t,1,xbuffer_t> iti1(posscale);
        do { iti1.write(32767); } while (iti1.next());
        tensor_iterator_t<int16_t,1,xbuffer_t> iti2(negscale);
        do { iti2.write(32767); } while (iti2.next());
        tensor_iterator_t<uint8_t,1,xbuffer_t> iti3(posshift);
        do { iti3.write(15); } while (iti3.next());
        tensor_iterator_t<uint8_t,1,xbuffer_t> iti4(negshift);
        do { iti4.write(15); } while (iti4.next());
        tensor_iterator_t<int8_t,1,xbuffer_t> iti5(asymm);
        do { iti5.write(0); } while (iti5.next());

        pchan_xb = gtoa_params_impl_pchan<xbuffer_t>(*dummy_alloc, gtoa_shps);
        gtoa_pars.param_enc(bias, posscale, negscale, posshift, negshift, asymm, pchan_xb);
        gtoa_pars.get_rt_params(gtoa_rtpars);
    }

    void prepare_operands() {
        deep_copy(impl_cf, impl_cf_xb);
        deep_copy(impl_pad, impl_pad_xb);
        deep_copy(impl_l1buf, impl_l1buf_xb);

        xmalloc->alloc(impl_cf_csm);
        xmalloc->alloc(impl_pad_csm);
        xmalloc->alloc(impl_l1buf_csm);
        mem_write(impl_cf_csm, impl_cf);
        mem_write(impl_pad_csm, impl_pad);
        mem_write(impl_l1buf_csm, impl_l1buf);

        deep_copy(ab, ab_xb);
        xmalloc->alloc(ab_csm);
        mem_write(ab_csm, ab);

        pchan = gtoa_params_impl_pchan<buffer_t>(*xmalloc, gtoa_shps);
        deep_copy(pchan, pchan_xb);
        xmalloc->alloc(pchan_xm);
        mem_write(pchan_xm, pchan);

        vm_right_reserve = impl_spec_container_t<buffer_t>(*vmalloc, conv_shps.ishapeb);
        l1buf = impl_spec_container_t<buffer_t>(*vmalloc, gtoa_shps.oshape);
        xmalloc->alloc(l1buf_xm);
        mem_write(l1buf_xm, l1buf);

            printf("gtoa_out ofs=0x%lx\n", (unsigned long)((uint64_t)l1buf.data.get_ptr() - (uint64_t)vm_base));
    }

    void run_time() {
        npu::ctrl_dma_regs<npu_conv::conv_hlapi_t>& rgs(
            *reinterpret_cast<npu::ctrl_dma_regs<npu_conv::conv_hlapi_t>*>(get_mmio_base_conv()));
        ctrl_dma_regs<npu_act::act_hlapi_t>& activ_rgs(
            *reinterpret_cast<ctrl_dma_regs<npu_act::act_hlapi_t>*>(get_mmio_base_act()));

        conv_rt& cv(*create(*dmalloc, conv_rtpars));
        conv_rt_impl_spec* rt;
        xmalloc->alloc(rt);
        mem_write(&rt->mmio, &rgs);
        mem_write(&rt->ctrl, (uint32_t)0x101);
        cv.set_impl_params(*rt);
        shape<3> padpos = {0, 0, 0};
        shape<3>* padpos_csm;
        xmalloc->alloc(padpos_csm);
        mem_write(padpos_csm, padpos);
        cv.init_tile_params(*padpos_csm, *impl_cf_csm, *impl_pad_csm);
        cv.set_input(*impl_l1buf_csm);
        cv.set_output(*ab_csm);
        mmio_write(&rgs.int_enable, (uint32_t)0xffffffff);
        cv.prepare();

        gtoa_rt& act_rt(*create(*dmalloc, gtoa_rtpars));
        gtoa_rt_impl_spec* rtp;
        xmalloc->alloc(rtp);
        mem_write(&rtp->mmio, &activ_rgs);
        mem_write(&rtp->ctrl, (uint32_t)0x101);
        act_rt.set_impl_params(*rtp);
        act_rt.init_tile_params(*pchan_xm);
        act_rt.set_acc_input0(*ab_csm);
        act_rt.set_output(*l1buf_xm);
        mmio_write(&activ_rgs.int_enable, (uint32_t)0xffffffff);
        act_rt.prepare();

        cv.execute();
        wait_for(InterruptIDs::CONV);
            printf("conv status=%u res=%u\n",
                cv.get_impl_status(HLAPI_STATUS_SEL_O_STATUS),
                cv.get_impl_status(HLAPI_STATUS_SEL_O_RES));
        mmio_write(&rgs.int_clear, (uint32_t)0xffffffffU);
        plic_clear(InterruptIDs::CONV);

        act_rt.execute();
        wait_for(InterruptIDs::GTOA);
            printf("gtoa status=%u res=%u\n",
                act_rt.get_impl_status(HLAPI_STATUS_SEL_O_STATUS),
                act_rt.get_impl_status(HLAPI_STATUS_SEL_O_RES));
        mmio_write(&activ_rgs.int_clear, (uint32_t)0xffffffffU);
        plic_clear(InterruptIDs::GTOA);
    }

    void exec() {
        vmalloc     = new mem_alloc_t((uint64_t)vm_base, 0x80000);
        amalloc     = new mem_alloc_t((uint64_t)(am_base + 0x100000), 0x20000);
        dmalloc     = new mem_alloc_t((uint64_t)dm_base, 0x80000);
        xmalloc     = new mem_alloc_t((uint64_t)0x17000000, 0x3000000);
        dummy_alloc = new mem_alloc_t((uint64_t)0x1a000000, 0x3000000);

        aot_compile();
        prepare_operands();
        run_time();
    }
};

int main() {
    printf("enable PLIC\n");
    enable_plic();
    test_program* prg = new test_program;
    prg->exec();
    return 0;
}
#endif