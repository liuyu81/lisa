#pragma once

#include "npx_apis/tensor_api/tensor.hpp"
#include "npx_apis/tensor_api/tensor_conv_conv.hpp"
#include "npx_apis/npu_conv/common/tensor_api_impl/tensor_conv_types.hpp"
#include "npx_apis/shared/common/tensor_api_impl/tensor_mem_alloc.hpp"


using namespace std;
using namespace tensor::v200;


void encode_weights(coef_t * src_weights, coef_t * dst_weights, mem_alloc_t *xmalloc, const aoffset_t NI, const aoffset_t NO,
              const shape<3> oshp, const shape<3> fshp, const shape<3> sshp, const shape<3> dshp, const shape<3> plim) {
    printf("11111111111111111\n");
    conv_params<xbuffer_t> pars(
        1 /*GRP*/, NI /*NI*/, NO /*NO*/, oshp /*OSHP*/, fshp /*FSHP*/,
        sshp /*SSHP*/, dshp /*DSHP*/, plim /*PLIM*/, false /*UA*/, true /*KA*/,
        false /*FMDBL*/, false /*CFDBL*/, false /*CFZP*/);
    printf("22222222222222222\n");
    conv_params_impl_spec spc;
    printf("33333333333333333\n");
    pars.get_impl_params(spc);

    // TODO adaptive inn and onn
    spc.inn = 1;
    spc.onn = 1;
    printf("44444444444444444\n");
    pars.set_impl_params(spc);

    // get the shapes of input/output tensors
    conv_params_impl_shapes shps;
    printf("555555555555555555\n");
    pars.get_shapes(shps);
    printf("666666666666666666\n");

    cout << "conv mode: " << spc.conv_mode << endl;
    cout << "inn: " << spc.inn << endl;
    cout << "onn: " << spc.onn << endl;

    // TODO check grp > 1
    assert(shps.ishape[1] == 1);

    cout << "ishp: " << shps.ishape[0] << "," << shps.ishape[1] << ","
         << shps.ishape[2] << "," << shps.ishape[3] << "," << shps.ishape[4]
         << endl;
    cout << "oshp: " << shps.oshape[0] << "," << shps.oshape[1] << ","
         << shps.oshape[2] << "," << shps.oshape[3] << "," << shps.oshape[4]
         << endl;

    conv_params_impl_coef<xbuffer_t> impl_cf_xb = conv_params_impl_coef<xbuffer_t>(*xmalloc, shps);
    int k = 0;

    // coefficient
    xbuffer_t<coef_t> cibuf;
    xmalloc->alloc(cibuf, 1 * NI * fshp[0] * fshp[1] * 1 * NO * 1);
    tensor_t<coef_t, 7, xbuffer_t> citns(cibuf,
                                         {1, NI, fshp[0], fshp[1], 1, NO, 1});
    tensor_iterator_t<coef_t, 7, xbuffer_t> cit(citns);

    do {
        cit.write(src_weights[k]);
        k++;
    } while (cit.next());

    xbuffer_t<coef_t> tbuf;
    // NOTE: estimated temporary buffer size
    xmalloc->alloc(tbuf, citns.get_size() << 4);

    // coef encode
    pars.coef_enc(citns, impl_cf_xb, tbuf);

    // write to dst_weights
    coef_t *p_impl_cf_xb = reinterpret_cast<coef_t *>(impl_cf_xb.cbuf.get_base());
    for (int i = 0; i < impl_cf_xb.get_size() * sizeof(ixpix_t); i++) {
        dst_weights[i] = p_impl_cf_xb[i];
    }
}
