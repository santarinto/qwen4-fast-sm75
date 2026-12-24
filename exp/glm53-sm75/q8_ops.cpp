// CPU operator oracle for the S24 diagnostic runner. No model or activation dump.
#include <ggml.h>
#include <ggml-cpu.h>
#include <cmath>
#include <cstring>

using T = ggml_tensor;
struct Graph {
    ggml_context *c;
    explicit Graph(int tokens=1)
        : c(ggml_init({(tokens > 16 ? 256u : 32u)<<20, nullptr, false})) {}
    ~Graph() { ggml_free(c); }
    T *input(const float *data, int a, int b=1, int d=1, int e=1) {
        T *t = ggml_new_tensor_4d(c, GGML_TYPE_F32, a,b,d,e);
        if (data) memcpy(t->data, data, ggml_nbytes(t));
        else ggml_set_zero(t);
        return t;
    }
    T *norm(T *x, const float *weight) {
        return ggml_mul(c, ggml_rms_norm(c,x,1e-5f), input(weight,x->ne[0]));
    }
    int run(T *t, float *out) {
        auto *g = ggml_new_graph(c);
        ggml_build_forward_expand(g,t);
        int rc = ggml_graph_compute_with_ctx(c,g,1);
        if (!rc) memcpy(out,t->data,ggml_nbytes(t));
        return rc;
    }
};

// With GGML_LLAMAFILE a single RHS selects vec_dot instead of prompt SGEMM.
// Repeat only that column inside the product, then retain column 0 per head.
// No extra token is added to the attention mask or the recurrent state.
static T *prefill_mat(ggml_context *c, T *w, T *x) {
    if (x->ne[1] != 1) return ggml_mul_mat(c,w,x);
    T *pair = ggml_repeat_4d(c,x,x->ne[0],2,x->ne[2],x->ne[3]);
    T *m = ggml_mul_mat(c,w,pair);
    return ggml_cont(c,ggml_view_4d(c,m,m->ne[0],1,m->ne[2],m->ne[3],
                                    m->nb[1],m->nb[2],m->nb[3],0));
}

// Test-only trace of the two intermediates normally consumed inside the graph.
extern "C" int mix_trace(int n, const float *x, const float *fn, const float *base,
                         const float *scale, const float *weight, float *out, float *post, float *comb,
                         float *pre_out, float *read_out) {
    Graph h(n);
    auto c = h.c;
    T *s = h.input(x,4096,4,n);
    T *f = ggml_rms_norm(c,ggml_reshape_2d(c,s,16384,n),1e-5f);
    T *m = prefill_mat(c,h.input(fn,16384,24),f);
    auto gate = [&](int i) {
        auto v = ggml_view_2d(c,m,4,n,m->nb[1],i*4*sizeof(float));
        return ggml_sigmoid(c,ggml_add(c,ggml_mul(c,v,h.input(scale+i,1)),h.input(base+4*i,4)));
    };
    T *pre = ggml_scale_bias(c,gate(0),1,1e-6f);
    if (int rc = h.run(ggml_scale(c,gate(1),2),post)) return rc;
    if (int rc = h.run(ggml_dsv4_hc_comb(c,m,h.input(scale,3),h.input(base,24),1e-6f,20),comb)) return rc;
    T *read = ggml_dsv4_hc_pre(c,s,pre);
    if (int rc = h.run(h.norm(read,weight),out)) return rc;
    if (pre_out) memcpy(pre_out,pre->data,ggml_nbytes(pre));
    if (read_out) memcpy(read_out,read->data,ggml_nbytes(read));
    return 0;
}
extern "C" int mix(int n, const float *x, const float *fn, const float *base,
                   const float *scale, const float *weight, float *out, float *post, float *comb) {
    return mix_trace(n,x,fn,base,scale,weight,out,post,comb,nullptr,nullptr);
}
extern "C" int merge_hc(int n, const float *x, const float *res, const float *post,
                        const float *comb, float *out) {
    Graph h(n);
    return h.run(ggml_dsv4_hc_post(h.c,h.input(x,4096,n),h.input(res,4096,4,n),
                                   h.input(post,4,n),h.input(comb,4,4,n)),out);
}
// Test-only single stream, including activation and Q/K head normalization.
extern "C" int filter_trace(int n, int normalize, const float *padded, const float *taps, float *out) {
    Graph h(n);
    auto c = h.c;
    auto v = ggml_ssm_conv(c, h.input(padded,n+3,8192), h.input(taps,4,8192));
    auto z = ggml_reshape_3d(c,ggml_silu(c,v),128,64,n);
    if (normalize) z = ggml_scale(c,ggml_rms_norm(c,z,1e-6f/128),1/sqrtf(128));
    return h.run(z,out);
}

extern "C" int recurrence(int n, const float *qkv, const float *conv, const float *f,
                          const float *bias, const float *a, const float *beta,
                          const float *g, const float *weight, float *out, float *state) {
    Graph h(n);
    auto c = h.c;
    T *z[3];
    for (int i=0; i<3; ++i) {
        T *p = h.input(qkv+i*(n+3)*8192,n+3,8192);
        auto v = ggml_ssm_conv(c,p,h.input(conv+i*8192*4,4,8192));
        z[i] = ggml_reshape_3d(c,ggml_silu(c,v),128,64,n);
        if (i<2) z[i] = ggml_scale(c,ggml_rms_norm(c,z[i],1e-6f/128),1/sqrtf(128));
    }
    T *d = ggml_add(c,h.input(f,128,64,n),h.input(bias,128,64));
    d = ggml_mul(c,d,h.input(a,1,64));
    d = ggml_scale(c,ggml_sigmoid(c,ggml_scale(c,d,-1)),-5);
    T *b = ggml_sigmoid(c,h.input(beta,1,64,n));
    T *scan = ggml_gated_delta_net_ext(c,z[0],z[1],z[2],d,b,h.input(state,128,128,64),
                                       nullptr,nullptr,nullptr,nullptr,false);
    auto v = ggml_reshape_3d(c,ggml_view_1d(c,scan,n*8192,0),128,64,n);
    int rc = h.run(ggml_mul(c,h.norm(v,weight),ggml_sigmoid(c,h.input(g,128,64,n))),out);
    // GGML packs the final [head,value,key] snapshot immediately after the scan.
    if (!rc) memcpy(state,static_cast<float *>(scan->data)+n*8192,64*128*128*sizeof(float));
    return rc;
}
extern "C" int norm(int n,int d,const float *x,const float *w,float *out) {
    Graph h(n);
    return h.run(h.norm(h.input(x,d,n),w),out);
}
extern "C" int swiglu(int n,int d,const float *x,const float *u,float *out) {
    Graph h(n);
    return h.run(ggml_swiglu_clamp(h.c,h.input(x,d,n),h.input(u,d,n),10),out);
}
extern "C" int dots(int type,int n,int rows,int tokens,const void *w,const void *x,float *y) {
    auto traits = ggml_get_type_traits_cpu((ggml_type)type);
    auto pitch = ggml_row_size((ggml_type)type,n);
    auto stride = ggml_row_size(traits->vec_dot_type,n);
    for (int t=0;t<tokens;t++) for (int i=0;i<rows;i++)
        traits->vec_dot(n,y+t*rows+i,0,(const char*)w+i*pitch,0,(const char*)x+t*stride,0,1);
    return 0;
}

// The llama.cpp dump uses a padded, masked FP32 cache (256 slots).
extern "C" int absorb(int n, const float *q, const float *kv, const float *mask, float *y) {
    Graph h(n);
    auto c = h.c;
    auto k = h.input(kv,512,256);
    auto scores = prefill_mat(c,k,h.input(q,512,n,32));
    auto p = ggml_soft_max_ext(c,scores,h.input(mask,256,n),1.0f/16,0);
    return h.run(prefill_mat(c,ggml_cont(c,ggml_transpose(c,k)),p),y);
}

extern "C" int routing(int n,const float *x,const float *w,const float *bias,
                       float *logits,int *ids,float *weights) {
    Graph h(n);
    auto c = h.c;
    auto l = prefill_mat(c,h.input(w,4096,288),h.input(x,4096,n));
    auto probs = ggml_sigmoid(c,l);
    auto top = ggml_argsort_top_k(c,ggml_add(c,probs,h.input(bias,288)),8);
    auto selected = ggml_get_rows(c,ggml_reshape_3d(c,probs,1,288,n),top);
    auto raw = ggml_reshape_2d(c,selected,8,n);
    auto sum = ggml_clamp(c,ggml_sum_rows(c,raw),0x1p-14f,INFINITY);
    int rc = h.run(ggml_scale(c,ggml_div(c,raw,sum),2.5f),weights);
    if (!rc) {
        memcpy(logits,l->data,ggml_nbytes(l));
        for (int t=0;t<n;t++) memcpy(ids+8*t,(const char*)top->data+t*top->nb[1],8*sizeof(int));
    }
    return rc;
}
