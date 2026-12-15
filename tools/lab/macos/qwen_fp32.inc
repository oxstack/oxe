// Lab-only, for quantized matrix weights with dense FP32 inputs.
static void oxe_fp32_projection(const struct ggml_compute_params *p,struct ggml_tensor *y,bool routed) {
    struct ggml_tensor *w=y->src[0], *x=y->src[1], *id=y->src[2];
    ggml_to_float_t unpack=ggml_get_type_traits(w->type)->to_float;
    GGML_ASSERT(unpack && x->type==GGML_TYPE_F32 && x->nb[0]==4 && y->nb[0]==4);
    GGML_ASSERT(w->ne[0]==x->ne[0] && w->ne[1]==y->ne[0] && w->ne[3]==1 && x->ne[3]==1);
    GGML_ASSERT(w->ne[0]<=65536 && y->ne[3]==1 && (routed || (w->ne[2]==1 && x->ne[2]==1)));
    int nk=w->ne[0], ne=w->ne[2], nr=w->ne[1];
    int nt=routed ? y->ne[2] : y->ne[1], top=routed ? y->ne[1] : 1;
    GGML_ASSERT(nt<=6144 && top<=16 && ne<=256 && nk>0);
    int *index=malloc(sizeof(int)*nt*top);
    float *a=malloc(sizeof(float)*nk);
    GGML_ASSERT(index && a);
    for(int e=0;e<ne;++e){
        int count=0;
        for(int t=0;t<nt;++t)for(int j=0;j<top;++j){
            if(routed && *(const int32_t *)((char*)id->data+t*id->nb[1]+j*id->nb[0])!=e)continue;
            index[count++]=t*top+j;
        }
        if(!count)continue;
        for(int i=nr*p->ith/p->nth;i<nr*(p->ith+1)/p->nth;++i){
            unpack((char*)w->data+e*w->nb[2]+i*w->nb[1],a,nk);
            for(int u=0;u<count;++u){
                int t=index[u]/top, j=index[u]%top;
                const float *b=(const float *)((char*)x->data+(routed ? t*x->nb[2]+(j%x->ne[1])*x->nb[1] : t*x->nb[1]));
                float sum=0;
                #pragma clang loop vectorize(enable)
                for(int h=0;h<nk;++h)sum+=a[h]*b[h];
                *(float *)((char*)y->data+(routed?t*y->nb[2]+j*y->nb[1]:t*y->nb[1])+4*i)=sum;
            }
        }
    }
    free(index);free(a);
}
