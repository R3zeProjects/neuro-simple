// C++23 experimental CPU backend for the frozen ISB256. No training or CUDA claims.
#include <immintrin.h>
#include <array>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <limits>
using V=std::vector<float>;
constexpr int N=512,D=48,K=16,VV=32; constexpr int SUM0=96,RULE0=144,FPN_END=192,HIP0=320,BG0=368,BGD=32,CB0=432,CBD=64,UPD=4*D;
// Immutable weights copied into the plan; scratch is call-local, re-used across all steps.
enum W{REC,WH,WM,RH,RM,BG,READ,READB,PRED,PREDB,CORR,DOWN,UP,GH,OPS,OPB,FA,FB,NW};
enum X{RAW,U,GW,GR,KEY,VAL,GATE,INP,SEL,GATE0,INITIAL,OP,H0,M0,A0,AL0,ADDR,NX};
enum Y{HS,H1,M1,A1,AUX,STAT,AL1,LREAD,NY};
struct Edge{int id;float w;};
struct Plan{
 int mode,simd,approx,rank,sub; float decay=.995f; int policy=0; float rates_h[N]{},rates_m[N]{},router[3]{}; float fixed=-1.f; bool heterogeneous=false; int address_mode=0; float strength=1.f; bool compact_address=false; bool fused_address=false; V w[NW]; std::array<int,N+1> row{},col{}; std::vector<int> ids,cids; V sw,cw,scales; std::vector<int8_t> q8;std::vector<uint8_t> q4; std::array<V,4> poly; int segs=0; size_t bytes=0;
 Plan(const float*const* in,int mode_,int simd_,int approx_,int rank_):mode(mode_),simd(simd_),approx(approx_),rank(rank_),sub(approx_?approx_:16){
  int sz[NW]={N*N,N,N,N,N,BGD,D*VV,D,24*CBD,24,CBD*24,12*D,UPD*12,D*D,3*D*D,3*D,3*D*rank,3*rank*D};
  for(int i=0;i<NW;++i)if(sz[i] && (i!=REC||mode==0) && (i!=OPS||rank==0))w[i].assign(in[i],in[i]+sz[i]);
  if(mode!=0){for(int i=0;i<N;i++){row[i]=ids.size();float mx=0;for(int j=0;j<N;j++)if(in[REC][i*N+j]!=0){ids.push_back(j);sw.push_back(in[REC][i*N+j]);mx=std::max(mx,std::abs(sw.back()));}scales.push_back(mx>0?mx/(mode==4?7.f:127.f):1.f);}row[N]=ids.size();
   if(mode==2){for(int j=0;j<N;j++){col[j]=cids.size();for(int i=0;i<N;i++)if(in[REC][i*N+j]!=0){cids.push_back(i);cw.push_back(in[REC][i*N+j]);}}col[N]=cids.size();}
   if(mode==3||mode==4){if(mode==3)q8.resize(ids.size());else q4.resize((ids.size()+1)/2);for(int i=0;i<N;i++)for(int e=row[i];e<row[i+1];e++){int q=std::lround(sw[e]/scales[i]);if(mode==3)q8[e]=q;else q4[e/2]|=uint8_t((q&15)<<((e&1)*4));}V().swap(sw);}else V().swap(scales);
  }
  if(approx){segs=9*sub;for(auto& p:poly)p.resize(segs);for(int i=0;i<segs;i++){double a=double(i)/sub,b=double(i+1)/sub,fa=std::tanh(a),fb=std::tanh(b),da=(1-fa*fa)/sub,db=(1-fb*fb)/sub;poly[0][i]=fa;poly[1][i]=da;poly[2][i]=3*(fb-fa)-2*da-db;poly[3][i]=2*(fa-fb)+da+db;}}
  bytes=sizeof(*this);for(auto &v:w)bytes+=v.capacity()*4;for(auto &v:poly)bytes+=v.capacity()*4;bytes+=(ids.capacity()+cids.capacity())*sizeof(int)+(sw.capacity()+cw.capacity()+scales.capacity())*4+q8.capacity()+q4.capacity();
 }
 float tanh0(float x)const{if(!approx)return std::tanh(x);float a=std::abs(x)*sub;if(a>=segs)return std::copysign(1.f,x);int i=int(a);float t=a-i;float y=((poly[3][i]*t+poly[2][i])*t+poly[1][i])*t+poly[0][i];return std::copysign(std::min(1.f,y),x);}
 float sig(float x)const{return approx?.5f+.5f*tanh0(.5f*x):1.f/(1.f+std::exp(-x));}
 __m256 tv(__m256 x)const{if(!approx){alignas(32) float a[8];_mm256_store_ps(a,x);for(float &v:a)v=std::tanh(v);return _mm256_load_ps(a);}auto sign=_mm256_and_ps(x,_mm256_set1_ps(-0.f));auto a=_mm256_mul_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.f),x),_mm256_set1_ps(float(sub)));auto sat=_mm256_cmp_ps(a,_mm256_set1_ps(float(segs)),_CMP_GE_OQ);a=_mm256_min_ps(a,_mm256_set1_ps(float(segs)-1e-4f));auto idx=_mm256_cvttps_epi32(a);auto t=_mm256_sub_ps(a,_mm256_cvtepi32_ps(idx));auto y=_mm256_i32gather_ps(poly[3].data(),idx,4);for(int j=2;j>=0;j--)y=_mm256_fmadd_ps(y,t,_mm256_i32gather_ps(poly[j].data(),idx,4));y=_mm256_blendv_ps(_mm256_min_ps(y,_mm256_set1_ps(1.f)),_mm256_set1_ps(1.f),sat);return _mm256_or_ps(y,sign);}
 __m256 sv(__m256 x)const{if(approx)return _mm256_fmadd_ps(_mm256_set1_ps(.5f),tv(_mm256_mul_ps(x,_mm256_set1_ps(.5f))),_mm256_set1_ps(.5f));alignas(32) float a[8];_mm256_store_ps(a,x);for(float &v:a)v=1.f/(1.f+std::exp(-v));return _mm256_load_ps(a);}
 static float sum8(__m256 x){auto s=_mm_add_ps(_mm256_castps256_ps128(x),_mm256_extractf128_ps(x,1));s=_mm_hadd_ps(s,s);s=_mm_hadd_ps(s,s);return _mm_cvtss_f32(s);}
 float dot(const float*a,const float*b,int n)const{int j=0;float s=0;if(simd){__m256 v=_mm256_setzero_ps();for(;j+8<=n;j+=8)v=_mm256_fmadd_ps(_mm256_loadu_ps(a+j),_mm256_loadu_ps(b+j),v);s=sum8(v);}for(;j<n;j++)s+=a[j]*b[j];return s;}
 void mv(int id,const float*x,float*y,int r,int c,const float*b=nullptr)const{for(int i=0;i<r;i++)y[i]=dot(w[id].data()+i*c,x,c)+(b?b[i]:0.f);}
 void recurrence(const float*h,float*out,float*ref,int t,double& done,bool sum_active)const{
  if(mode==0){mv(REC,h,out,N,N);done+=N*N;return;}
  if(mode==2){if(t%32==0){std::fill(out,out+N,0.f);std::copy(h,h+N,ref);for(int j=0;j<N;j++)for(int e=col[j];e<col[j+1];e++)out[cids[e]]+=cw[e]*h[j];done+=cids.size();}else{for(int j=0;j<N;j++){float d=h[j]-ref[j];if(d!=0.f){ref[j]=h[j];done+=col[j+1]-col[j];for(int e=col[j];e<col[j+1];e++)out[cids[e]]+=cw[e]*d;}}}return;}
  if(mode==3||mode==4){float mx=0;for(int j=0;j<N;j++)mx=std::max(mx,std::abs(h[j]));float scale=mx>0?mx/127.f:1.f,inv=1.f/scale;int8_t qh[N];for(int j=0;j<N;j++)qh[j]=std::clamp(int(std::nearbyint(h[j]*inv)),-127,127);for(int i=0;i<N;i++){int32_t s=0;for(int e=row[i];e<row[i+1];e++){int q;if(mode==3)q=q8[e];else{q=(q4[e/2]>>((e&1)*4))&15;if(q>=8)q-=16;}s+=q*int(qh[ids[e]]);}out[i]=float(s)*scale*scales[i];}done+=ids.size();return;}
  for(int i=0;i<N;i++){if(mode==5 && ((i>=RULE0&&i<FPN_END)||(i>=SUM0&&i<RULE0&&!sum_active))){out[i]=0;continue;}float s=0;int e=row[i],end=row[i+1];if(simd){__m256 v=_mm256_setzero_ps();for(;e+8<=end;e+=8)v=_mm256_fmadd_ps(_mm256_loadu_ps(sw.data()+e),_mm256_i32gather_ps(h,_mm256_loadu_si256((const __m256i*)(ids.data()+e)),4),v);s=sum8(v);}for(;e<end;e++)s+=sw[e]*h[ids[e]];out[i]=s;done+=end-row[i];}
 }
 void state(const float*h,const float*m,const float*d,const float*gw,const float*gr,float*hn,float*mn,float*gg,bool sum_active,bool rule_active)const{
  int j=0; // Work-role gate and base state in FPN are unused; compute only its memory gate.
  if(simd)for(;j<N;j+=8){if(mode==5&&((j>=SUM0&&j<RULE0&&!sum_active)||(j>=RULE0&&j<FPN_END&&!rule_active)))continue;auto hh=_mm256_loadu_ps(h+j),mm=_mm256_loadu_ps(m+j);auto g=sv(_mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(gw+j),_mm256_mul_ps(_mm256_loadu_ps(w[WH].data()+j),hh)),_mm256_mul_ps(_mm256_loadu_ps(w[WM].data()+j),mm)));_mm256_storeu_ps(gg+j,g);if(j>=SUM0&&j<FPN_END)continue;
    auto z=_mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(.25f),hh),_mm256_mul_ps(_mm256_set1_ps(.75f),tv(_mm256_loadu_ps(d+j))));auto r=sv(_mm256_add_ps(_mm256_add_ps(_mm256_loadu_ps(gr+j),_mm256_mul_ps(_mm256_loadu_ps(w[RH].data()+j),hh)),_mm256_mul_ps(_mm256_loadu_ps(w[RM].data()+j),mm)));auto mm1=_mm256_add_ps(_mm256_mul_ps(_mm256_sub_ps(_mm256_set1_ps(1.f),g),mm),_mm256_mul_ps(g,z));auto hh1=_mm256_add_ps(_mm256_mul_ps(r,z),_mm256_mul_ps(_mm256_sub_ps(_mm256_set1_ps(1.f),r),mm1));if(fused_address&&heterogeneous){hh1=_mm256_add_ps(hh,_mm256_mul_ps(_mm256_loadu_ps(rates_h+j),_mm256_sub_ps(hh1,hh)));mm1=_mm256_add_ps(mm,_mm256_mul_ps(_mm256_loadu_ps(rates_m+j),_mm256_sub_ps(mm1,mm)));}_mm256_storeu_ps(mn+j,mm1);_mm256_storeu_ps(hn+j,hh1);}
  for(;j<N;j++){if(mode==5&&((j>=SUM0&&j<RULE0&&!sum_active)||(j>=RULE0&&j<FPN_END&&!rule_active)))continue;float g=sig(gw[j]+w[WH][j]*h[j]+w[WM][j]*m[j]);gg[j]=g;if(j>=SUM0&&j<FPN_END)continue;float z=.25f*h[j]+.75f*tanh0(d[j]),r=sig(gr[j]+w[RH][j]*h[j]+w[RM][j]*m[j]);mn[j]=(1-g)*m[j]+g*z;hn[j]=r*z+(1-r)*mn[j];if(fused_address&&heterogeneous){hn[j]=h[j]+rates_h[j]*(hn[j]-h[j]);mn[j]=m[j]+rates_m[j]*(mn[j]-m[j]);}}
 }
 void run(const float*const* x,float*const* y,int B,int T,bool started,bool last_only=false)const{
  const int lk=compact_address?4:K; const int lm=lk*VV;
  double aux=0,done=0; // local scratch, one allocation on stack, reused across all steps and samples
  alignas(32) float h[N],m[N],hn[N],mn[N],gg[N],d[N],rec[N],ref[N],mem[K*VV],longmem[K*VV],old[VV],longold[VV],err[24],read[D],pred[24],corr[CBD],work[D],low[12],up[UPD],gtemp[D],optemp[D];
  for(int b=0;b<B;b++){std::copy(x[H0]+b*N,x[H0]+(b+1)*N,h);std::copy(x[M0]+b*N,x[M0]+(b+1)*N,m);std::copy(x[A0]+b*K*VV,x[A0]+(b+1)*K*VV,mem);std::copy(x[AL0]+b*lm,x[AL0]+(b+1)*lm,longmem);
   for(int t=0;t<T;t++){int bt=b*T+t;const float*raw=x[RAW]+bt*24,*u=x[U]+bt*N,*gw=x[GW]+bt*N,*gr=x[GR]+bt*N,*key=x[KEY]+bt*K,*val=x[VAL]+bt*VV;
    recurrence(h,rec,ref,t,done,raw[11]!=0);for(int j=0;j<N;j++)d[j]=(u[j]+rec[j])+.5f*m[j];
    float g=sig(x[GATE][bt]+dot(w[BG].data(),h+BG0,BGD));
    if(address_mode){
      const float*addr=compact_address&&fused_address?raw:x[ADDR]+bt*lk;float p=std::clamp(raw[8],0.f,1.f)*strength,qry=std::clamp(raw[9],0.f,1.f);
      std::fill(old,old+VV,0.f);std::fill(longold,longold+VV,0.f);
      if(fused_address&&simd){__m256 r[4]={_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps()};for(int k=0;k<K;k++){auto q=_mm256_set1_ps(key[k]);for(int j=0;j<4;j++)r[j]=_mm256_add_ps(r[j],_mm256_mul_ps(q,_mm256_loadu_ps(mem+k*VV+j*8)));}for(int j=0;j<4;j++)_mm256_storeu_ps(old+j*8,r[j]);}
      else for(int k=0;k<K;k++)for(int j=0;j<VV;j++)old[j]+=key[k]*mem[k*VV+j];
      int address_id=0;if(compact_address)for(int k=1;k<lk;k++)if(addr[k]>addr[address_id])address_id=k;
      if(p!=0.f||qry!=0.f||address_mode==2){if(compact_address)std::copy(longmem+address_id*VV,longmem+(address_id+1)*VV,longold);else for(int k=0;k<lk;k++)for(int j=0;j<VV;j++)longold[j]+=addr[k]*longmem[k*VV+j];}
      if(fused_address&&simd){__m256 delta[4];for(int j=0;j<4;j++)delta[j]=_mm256_sub_ps(_mm256_loadu_ps(val+j*8),_mm256_loadu_ps(old+j*8));auto dc=_mm256_set1_ps(decay);for(int k=0;k<K;k++){auto q=_mm256_set1_ps(g*key[k]);for(int j=0;j<4;j++){float*ptr=mem+k*VV+j*8;_mm256_storeu_ps(ptr,_mm256_add_ps(_mm256_mul_ps(dc,_mm256_loadu_ps(ptr)),_mm256_mul_ps(q,delta[j])));}}}
      else for(int k=0;k<K;k++){float q=g*key[k];for(int j=0;j<VV;j++)mem[k*VV+j]=decay*mem[k*VV+j]+q*(val[j]-old[j]);}
      if(p!=0.f){if(compact_address){for(int j=0;j<VV;j++)longmem[address_id*VV+j]+=p*(val[j]-longold[j]);}else for(int k=0;k<lk;k++){float q=p*addr[k];for(int j=0;j<VV;j++)longmem[k*VV+j]+=q*(val[j]-longold[j]);}}
      if(!last_only||t==T-1)for(int j=0;j<VV;j++)y[LREAD][(last_only?b:bt)*VV+j]=qry*longold[j];
      float mix=address_mode==2?1.f:qry;for(int j=0;j<VV;j++)old[j]+=mix*(longold[j]-old[j]);
    }else{
    std::fill(old,old+VV,0.f);std::fill(longold,longold+VV,0.f);
    for(int k=0;k<K;k++)for(int j=0;j<VV;j++){old[j]+=key[k]*mem[k*VV+j];longold[j]+=key[k]*longmem[k*VV+j];}
    float p=std::clamp(raw[8],0.f,1.f),gl=g*p,al=1.f-(1.f-decay)*gl;
    for(int k=0;k<K;k++){float q=g*key[k];for(int j=0;j<VV;j++)mem[k*VV+j]=decay*mem[k*VV+j]+q*(val[j]-old[j]);}
    if(gl!=0.f){for(int k=0;k<K;k++){float q=gl*key[k];for(int j=0;j<VV;j++)longmem[k*VV+j]=al*longmem[k*VV+j]+q*(val[j]-longold[j]);}}
    // Gate depends only on current causal retrievals, not task labels or future inputs.
    float ef=dot(old,old,VV),el=dot(longold,longold,VV),diff=0;
    for(int j=0;j<VV;j++){float v=old[j]-longold[j];diff+=v*v;}
    float den=ef+el+1e-6f;
    float mix=fixed>=0.f?fixed:sig(router[0]+router[1]*(ef-el)/den+router[2]*diff/den);
    for(int j=0;j<VV;j++)old[j]=mix*old[j]+(1.f-mix)*longold[j];
    }
    mv(READ,old,read,D,VV,w[READB].data());for(int j=0;j<D;j++)d[HIP0+j]+=read[j];
    if(t||started){mv(PRED,h+CB0,pred,24,CBD,w[PREDB].data());for(int j=0;j<24;j++){err[j]=raw[j]-pred[j];aux+=double(err[j])*err[j];}mv(CORR,err,corr,CBD,24);for(int j=0;j<CBD;j++)d[CB0+j]+=corr[j];}
    state(h,m,d,gw,gr,hn,mn,gg,raw[11]!=0,std::max(raw[21],raw[22])!=0);
    float ev=raw[11];if(ev!=0){mv(DOWN,h+SUM0,low,12,D);mv(UP,low,up,UPD,12);mv(GH,h+SUM0,gtemp,D,D);const float*wt=x[SEL]+bt*4,*inp=x[INP]+bt*D,*g0=x[GATE0]+bt*D;
     for(int j=0;j<D;j++){float delta=0;for(int e=0;e<4;e++)delta+=up[e*D+j]*wt[e];float c=std::tanh((inp[j]+delta)+d[SUM0+j]);work[j]=h[SUM0+j]+(1.f/(1.f+std::exp(-(g0[j]+gtemp[j]))))*(c-h[SUM0+j]);}}
    for(int j=0;j<D;j++){int i=SUM0+j;if(ev==0){hn[i]=h[i];mn[i]=m[i];}else{float mm=(1-gg[i])*m[i]+gg[i]*work[j];hn[i]=h[i]+ev*(work[j]-h[i]);mn[i]=m[i]+ev*(mm-m[i]);}}
    ev=std::max(raw[21],raw[22]);if(ev!=0){if(raw[22]>0){std::copy(x[INITIAL]+bt*D,x[INITIAL]+(bt+1)*D,work);}else{std::fill(work,work+D,0.f);const float*ops=x[OP]+bt*3;for(int k=0;k<3;k++)if(ops[k]!=0){if(rank){for(int j=0;j<rank;j++)low[j]=dot(w[FB].data()+(k*rank+j)*D,h+RULE0,D);for(int j=0;j<D;j++)optemp[j]=dot(w[FA].data()+(k*D+j)*rank,low,rank)+w[OPB][k*D+j];}else{for(int j=0;j<D;j++)optemp[j]=dot(w[OPS].data()+(k*D+j)*D,h+RULE0,D)+w[OPB][k*D+j];}for(int j=0;j<D;j++)work[j]+=ops[k]*optemp[j];}for(int j=0;j<D;j++)work[j]=std::tanh(work[j]);}}
    for(int j=0;j<D;j++){int i=RULE0+j;if(ev==0){hn[i]=h[i];mn[i]=m[i];}else{float mm=(1-gg[i])*m[i]+gg[i]*work[j];hn[i]=h[i]+ev*(work[j]-h[i]);mn[i]=m[i]+ev*(mm-m[i]);}}
    if(heterogeneous&&!fused_address){for(int j=0;j<N;j++)if(j<SUM0||j>=FPN_END){hn[j]=h[j]+rates_h[j]*(hn[j]-h[j]);mn[j]=m[j]+rates_m[j]*(mn[j]-m[j]);}}
    std::copy(hn,hn+N,h);std::copy(mn,mn+N,m);if(!last_only||t==T-1)std::copy(h,h+N,y[HS]+(last_only?b:bt)*N);
   }std::copy(h,h+N,y[H1]+b*N);std::copy(m,m+N,y[M1]+b*N);std::copy(mem,mem+K*VV,y[A1]+b*K*VV);std::copy(longmem,longmem+lm,y[AL1]+b*lm);
  }*y[AUX]=float(aux/(B*24));*y[STAT]=float(done);
 }
};
extern "C" {
void* plan_create(const float*const* w,int mode,int simd,int approx,int rank){try{return new Plan(w,mode,simd,approx,rank);}catch(...){return nullptr;}}
void plan_memory(void*p,float decay,int policy){auto*q=static_cast<Plan*>(p);q->decay=decay;q->policy=policy;}
void plan_merge(void*p,const float*h,const float*m,const float*r,float fixed,int hetero){auto*q=static_cast<Plan*>(p);std::copy(h,h+N,q->rates_h);std::copy(m,m+N,q->rates_m);std::copy(r,r+3,q->router);q->fixed=fixed;q->heterogeneous=hetero!=0;}
void plan_address(void*p,int mode,float strength,int compact,int fused){auto*q=static_cast<Plan*>(p);q->address_mode=mode;q->strength=strength;q->compact_address=compact!=0;q->fused_address=fused!=0;}
void plan_destroy(void*p){delete static_cast<Plan*>(p);}
size_t plan_bytes(void*p){return static_cast<Plan*>(p)->bytes;}
void plan_run(void*p,const float*const*x,float*const*y,int b,int t,int started){static_cast<Plan*>(p)->run(x,y,b,t,started);}
void plan_run_last(void*p,const float*const*x,float*const*y,int b,int t,int started){static_cast<Plan*>(p)->run(x,y,b,t,started,true);}
void activation_eval(void*p,const float*x,float*y,float*z,int n){auto& q=*static_cast<Plan*>(p);for(int j=0;j<n;j++){y[j]=q.tanh0(x[j]);z[j]=q.sig(x[j]);}}
}
