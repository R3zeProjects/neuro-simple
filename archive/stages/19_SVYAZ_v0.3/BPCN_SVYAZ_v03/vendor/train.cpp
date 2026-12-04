// Fused FP32 state cell with analytical first-order backward. CPU only.
#include <cmath>
#include <algorithm>
#include <cstddef>
extern "C" {
void cell_forward(const float* h,const float* m,const float*d,const float*gw,const float*gr,const float*wh,const float*wm,const float*rh,const float*rm,float*hn,float*mn,float*g,float*z,float*r,float*th,int B,int N){
 for(int b=0;b<B;b++)for(int j=0;j<N;j++){int i=b*N+j;th[i]=std::tanh(d[i]);z[i]=.25f*h[i]+.75f*th[i];g[i]=1.f/(1.f+std::exp(-(gw[i]+wh[j]*h[i]+wm[j]*m[i])));r[i]=1.f/(1.f+std::exp(-(gr[i]+rh[j]*h[i]+rm[j]*m[i])));mn[i]=(1-g[i])*m[i]+g[i]*z[i];hn[i]=r[i]*z[i]+(1-r[i])*mn[i];}
}
void cell_backward(const float*h,const float*m,const float*wh,const float*wm,const float*rh,const float*rm,const float*mn,const float*g,const float*z,const float*r,const float*th,const float*dh1,const float*dm1,const float*dg1,float*dh,float*dm,float*dd,float*dgw,float*dgr,float*dwh,float*dwm,float*drh,float*drm,int B,int N){
 std::fill(dwh,dwh+N,0.f);std::fill(dwm,dwm+N,0.f);std::fill(drh,drh+N,0.f);std::fill(drm,drm+N,0.f);
 for(int b=0;b<B;b++)for(int j=0;j<N;j++){int i=b*N+j;float v=dm1[i]+dh1[i]*(1-r[i]),dz=dh1[i]*r[i]+v*g[i],dg=(dg1[i]+v*(z[i]-m[i]))*g[i]*(1-g[i]),dr=dh1[i]*(z[i]-mn[i])*r[i]*(1-r[i]);dh[i]=.25f*dz+dg*wh[j]+dr*rh[j];dm[i]=v*(1-g[i])+dg*wm[j]+dr*rm[j];dd[i]=.75f*dz*(1-th[i]*th[i]);dgw[i]=dg;dgr[i]=dr;dwh[j]+=dg*h[i];dwm[j]+=dg*m[i];drh[j]+=dr*h[i];drm[j]+=dr*m[i];}
}
}
