// CPU-only llama.cpp probe. Run in a fresh directory. Default stop after layer 3.
#include "llama.h"
#include "ggml-cpu.h"
#include <cstdio>
#include <cstdlib>
#include <string>
#include <set>

static bool trunk = false;
static bool capture(ggml_tensor *t, bool ask, void *) {
    static const std::set<std::string> wanted = {
        "l_out-0", "l_out-1", "l_out-2", "l_out-3", "attn_norm-3",
        "q_resid-3", "kv_cmpr-3", "indexer_pool_k_new-3", "indexer_score-3",
        "attn_out-3", "hc_attn_post-3", "ffn_norm-3", "ffn_moe_logits-3",
        "ffn_moe_topk-3", "ffn_moe_weights_scaled-3", "ffn_moe_out-3", "ffn_shexp-3"
    };
    std::string name(t->name);
    if (ask) {
        if (!trunk) return wanted.count(name) || name=="attn_norm-4";
        return wanted.count(name) || name=="result_output" || name=="result_norm"
            || name=="q_absorbed-3" || name=="kqv-3" || name=="kq_soft_max-3"
            || name.rfind("l_out-",0)==0 || name.rfind("ffn_moe_topk-",0)==0;
    }
    if (name=="attn_norm-4") std::_Exit(4);
    fprintf(stderr, "capture %s %s %ld %ld %ld %ld\n", t->name, ggml_type_name(t->type),
            t->ne[0],t->ne[1],t->ne[2],t->ne[3]);
    if ((t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_I32) || t->nb[0]!=4) return true;
    FILE *fp = fopen((name+".bin").c_str(),"wbx");
    if (!fp) std::_Exit(5);
    for (int i=0;i<t->ne[3];++i)
        for (int j=0;j<t->ne[2];++j)
            for (int k=0;k<t->ne[1];++k) {
                const auto offset = i*t->nb[3]+j*t->nb[2]+k*t->nb[1];
                if (fwrite((const char*)t->data+offset,4,t->ne[0],fp)!=size_t(t->ne[0])) std::_Exit(6);
            }
    if (fclose(fp)) std::_Exit(7);
    // This standalone process has no other work. Do not schedule later graph splits.
    if (name==(trunk ? "result_output" : "l_out-3")) std::_Exit(0);
    return true;
}

int main(int argc, char **argv) {
    const bool step2 = argc==3 && std::string(argv[2])=="--step2";
    trunk = step2 || (argc==3 && std::string(argv[2])=="--trunk");
    if (argc!=2 && !trunk) return 1;
    llama_backend_init();
    llama_numa_init(GGML_NUMA_STRATEGY_DISTRIBUTE);
    if (!ggml_is_numa()) return 2; // prevent MAP_POPULATE of the entire S24
    auto p=llama_model_default_params();
    p.n_gpu_layers=0;
    p.use_extra_bufts=false;
    p.load_mode=LLAMA_LOAD_MODE_MMAP;
    auto *model=llama_model_load_from_file(argv[1],p);
    if (!model) return 3;
    auto cp=llama_context_default_params();
    cp.n_threads=cp.n_threads_batch=2;
    cp.n_ctx=cp.n_batch=cp.n_ubatch=512;
    cp.type_k=cp.type_v=GGML_TYPE_F32;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.cb_eval=capture;
    auto *ctx=llama_init_from_model(model,cp);
    if (!ctx) return 8;
    llama_token ids[]={154822,154824,154826,25062,287,25};
    auto batch=llama_batch_get_one(ids,step2 ? 6 : 5);
    const int rc=llama_decode(ctx,batch);
    fprintf(stderr,"missing target output, decode rc=%d\n",rc);
    return 9;
}
