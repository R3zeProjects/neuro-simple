"""Reproducibly derive the merge backend from the vendored v0.4 native core."""
from pathlib import Path
R=Path(__file__).resolve().parent
s=(R/'vendor/native512.cpp').read_text()
s=s.replace('enum X{RAW,U,GW,GR,KEY,VAL,GATE,INP,SEL,GATE0,INITIAL,OP,H0,M0,A0,NX};','enum X{RAW,U,GW,GR,KEY,VAL,GATE,INP,SEL,GATE0,INITIAL,OP,H0,M0,A0,AL0,NX};')
s=s.replace('enum Y{HS,H1,M1,A1,AUX,STAT,NY};','enum Y{HS,H1,M1,A1,AUX,STAT,AL1,NY};')
s=s.replace('int policy=0; V w[NW];','int policy=0; float rates_h[N]{},rates_m[N]{},router[3]{}; float fixed=-1.f; bool heterogeneous=false; V w[NW];')
s=s.replace('mem[K*VV],old[VV],','mem[K*VV],longmem[K*VV],old[VV],longold[VV],')
s=s.replace('x[A0]+(b+1)*K*VV,mem);','x[A0]+(b+1)*K*VV,mem);std::copy(x[AL0]+b*K*VV,x[AL0]+(b+1)*K*VV,longmem);')
a=s.index('    float g=sig(x[GATE]');b=s.index('    mv(READ,old',a)
s=s[:a]+'''    float g=sig(x[GATE][bt]+dot(w[BG].data(),h+BG0,BGD));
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
''' +s[b:]
s=s.replace('    std::copy(hn,hn+N,h);','    if(heterogeneous){for(int j=0;j<N;j++)if(j<SUM0||j>=FPN_END){hn[j]=h[j]+rates_h[j]*(hn[j]-h[j]);mn[j]=m[j]+rates_m[j]*(mn[j]-m[j]);}}\n    std::copy(hn,hn+N,h);')
s=s.replace('std::copy(mem,mem+K*VV,y[A1]+b*K*VV);','std::copy(mem,mem+K*VV,y[A1]+b*K*VV);std::copy(longmem,longmem+K*VV,y[AL1]+b*K*VV);')
s=s.replace('void plan_destroy(void*p)', 'void plan_merge(void*p,const float*h,const float*m,const float*r,float fixed,int hetero){auto*q=static_cast<Plan*>(p);std::copy(h,h+N,q->rates_h);std::copy(m,m+N,q->rates_m);std::copy(r,r+3,q->router);q->fixed=fixed;q->heterogeneous=hetero!=0;}\nvoid plan_destroy(void*p)')
(R/'native_merge.cpp').write_text(s)
