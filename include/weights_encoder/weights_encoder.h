#pragma once

#include "npx_apis/tensor_api/tensor.hpp"
#include "npx_apis/tensor_api/tensor_conv_conv.hpp"
#include "npx_apis/npu_conv/common/tensor_api_impl/tensor_conv_types.hpp"
#include "npx_apis/shared/common/tensor_api_impl/tensor_mem_alloc.hpp"
#include "npx_apis/utils/align_malloc.hpp"


using namespace std;
using namespace tensor::v200;


void encode_weights(coef_t * src_weights, coef_t * dst_weights, const aoffset_t NI, const aoffset_t NO,
              const shape<3> oshp, const shape<3> fshp, const shape<3> sshp, const shape<3> dshp, const shape<3> plim,
              bool force_slow = false) {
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

    // get the shapes of input/output tensors
    conv_params_impl_shapes shps;
    pars.get_shapes(shps);

    // TODO check grp > 1
    assert(shps.ishape[1] == 1);

    xbuffer_t<coef_t> buf;
    align_malloc(buf, shps.cshape * sizeof(ixpix_t));
    conv_params_impl_coef<xbuffer_t> impl_cf_xb = conv_params_impl_coef<xbuffer_t>(buf, shps);

    // coefficient
    xbuffer_t<coef_t> cibuf;
    align_malloc(cibuf, (size_t)(1 * NI * fshp[0] * fshp[1] * 1 * NO * 1));
    tensor_t<coef_t, 7, xbuffer_t> citns(cibuf, {1, NI, fshp[0], fshp[1], 1, NO, 1});
    tensor_iterator_t<coef_t, 7, xbuffer_t> cit(citns);
    
    int k = 0;
    do {
        cit.write(src_weights[k]);
        k++;
    } while (cit.next());

    xbuffer_t<coef_t> tbuf;
    // NOTE: estimated temporary buffer size
    // xmalloc->alloc(tbuf, citns.get_size() << 4);
    align_malloc(tbuf, citns.get_size() << 4);
    coef_t *tbuf_base = tbuf.get_base(); // save before coef_enc modifies tbuf

    // coef encode
    pars.coef_enc(citns, impl_cf_xb, tbuf, force_slow);

    // write to dst_weights
    coef_t *p_impl_cf_xb = reinterpret_cast<coef_t *>(impl_cf_xb.cbuf.get_base());
    for (int i = 0; i < impl_cf_xb.get_size() * sizeof(ixpix_t); i++) {
        dst_weights[i] = p_impl_cf_xb[i];
    }

    // free
    align_free(buf);
    align_free(cibuf);
    std::free(tbuf_base);
}
