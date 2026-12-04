// Bounded exact facts + normalized neural-key similarity. CPU, C++23, AVX2.
#include <array>
#include <vector>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <limits>
#include <algorithm>
#include <new>
#include <immintrin.h>
#include <stdexcept>
namespace {
constexpr size_t KEY=64, VALUE=128, DIM=32;
constexpr uint32_t EMPTY=UINT32_MAX;
enum Result:int {OK=1,MISS=0,FULL=-1,INVALID=-2,AMBIGUOUS=-3};
struct Entry { uint64_t hash{}; uint16_t klen{},vlen{}; bool feature{}; std::array<uint8_t,KEY> key{}; std::array<uint8_t,VALUE> value{}; };
struct Store {
    std::vector<Entry> rows;
    std::vector<uint32_t> table;
    std::vector<std::array<float,DIM>> vectors;
    size_t count=0;
    unsigned bits;
    explicit Store(size_t cap,unsigned b,bool semantic):rows(cap),vectors(semantic?cap:0),bits(b) {size_t n=1;while(n<2*cap)n<<=1;table.assign(n,EMPTY);}
    uint64_t hash(const uint8_t* k,size_t n) const noexcept {uint64_t x=14695981039346656037ull;for(size_t i=0;i<n;++i){x^=k[i];x*=1099511628211ull;}return bits==64?x:x&((uint64_t{1}<<bits)-1);}
    size_t bucket(const uint8_t*k,size_t n,uint64_t h)const noexcept {size_t m=table.size()-1,p=h&m;while(table[p]!=EMPTY){auto&e=rows[table[p]];if(e.hash==h&&e.klen==n&&std::memcmp(e.key.data(),k,n)==0)break;p=(p+1)&m;}return p;}
};
bool norm(const float*in,std::array<float,DIM>&out) noexcept {if(!in)return false;double s=0;for(size_t i=0;i<DIM;++i){if(!std::isfinite(in[i]))return false;s+=double(in[i])*in[i];}if(!std::isfinite(s)||s<=1e-20)return false;double inv=1/std::sqrt(s);for(size_t i=0;i<DIM;++i)out[i]=float(in[i]*inv);return true;}
float dot(const float*a,const float*b) noexcept {__m256 r=_mm256_setzero_ps();for(int i=0;i<32;i+=8)r=_mm256_fmadd_ps(_mm256_loadu_ps(a+i),_mm256_loadu_ps(b+i),r);auto v=_mm_add_ps(_mm256_castps256_ps128(r),_mm256_extractf128_ps(r,1));v=_mm_hadd_ps(v,v);v=_mm_hadd_ps(v,v);return _mm_cvtss_f32(v);}
int output(const Entry&e,uint8_t*v,size_t cap,size_t*n)noexcept {if(!n||cap<e.vlen||(!v&&e.vlen))return INVALID;*n=e.vlen;if(e.vlen)std::memcpy(v,e.value.data(),e.vlen);return OK;}
}
extern "C" {
void* fact_create(size_t cap,unsigned bits) noexcept {if(!cap||cap>65536||bits>64)return nullptr;try{return new Store(cap,bits,true);}catch(...){return nullptr;}}
void* fact_create_ex(size_t cap,unsigned bits,int semantic) noexcept {if(!cap||cap>65536||bits>64)return nullptr;try{return new Store(cap,bits,semantic!=0);}catch(...){return nullptr;}}
void fact_destroy(void*p)noexcept {delete static_cast<Store*>(p);}
size_t fact_count(const void*p)noexcept{return p?static_cast<const Store*>(p)->count:0;}
size_t fact_bytes(const void*p)noexcept{if(!p)return 0;auto&s=*static_cast<const Store*>(p);return sizeof(Store)+s.rows.capacity()*sizeof(Entry)+s.table.capacity()*sizeof(uint32_t)+s.vectors.capacity()*sizeof(std::array<float,DIM>);}
void fact_clear(void*p)noexcept{if(!p)return;auto&s=*static_cast<Store*>(p);s.count=0;std::fill(s.table.begin(),s.table.end(),EMPTY);std::fill(s.rows.begin(),s.rows.end(),Entry{});std::fill(s.vectors.begin(),s.vectors.end(),std::array<float,DIM>{});}
int fact_put(void*p,const uint8_t*k,size_t kn,const uint8_t*v,size_t vn,const float*f)noexcept{
 if(!p||!k||!kn||kn>KEY||vn>VALUE||(!v&&vn))return INVALID;
 std::array<float,DIM> q{};if(f&&!norm(f,q))return INVALID;
 auto&s=*static_cast<Store*>(p);if(f&&s.vectors.empty())return INVALID;auto h=s.hash(k,kn);auto b=s.bucket(k,kn,h);auto i=s.table[b];
 if(i==EMPTY){if(s.count==s.rows.size())return FULL;i=uint32_t(s.count++);s.table[b]=i;}
 Entry e{};e.hash=h;e.klen=uint16_t(kn);e.vlen=uint16_t(vn);e.feature=f!=nullptr;if(!s.vectors.empty())s.vectors[i]=q;std::memcpy(e.key.data(),k,kn);if(vn)std::memcpy(e.value.data(),v,vn);s.rows[i]=e;return OK;
}
int fact_get(const void*p,const uint8_t*k,size_t kn,uint8_t*v,size_t cap,size_t*n)noexcept{
 if(!p||!k||!kn||kn>KEY||!n)return INVALID;*n=0;auto&s=*static_cast<const Store*>(p);auto i=s.table[s.bucket(k,kn,s.hash(k,kn))];return i==EMPTY?MISS:output(s.rows[i],v,cap,n);
}
int fact_semantic(const void*p,const float*f,float threshold,float margin,uint8_t*v,size_t cap,size_t*n,float*score)noexcept{
 if(!p||!n||!score||!std::isfinite(threshold)||!std::isfinite(margin)||threshold< -1||threshold>1||margin<0||margin>2)return INVALID;
 *n=0;*score=-1;std::array<float,DIM>q{};if(!norm(f,q))return INVALID;
 auto&s=*static_cast<const Store*>(p);if(s.vectors.empty())return INVALID;float best=-2,second=-2;size_t idx=0;
 for(size_t i=0;i<s.count;++i){auto&e=s.rows[i];if(!e.feature)continue;float z=dot(q.data(),s.vectors[i].data());if(z>best){second=best;best=z;idx=i;}else if(z>second)second=z;}
 *score=best;if(best< threshold)return MISS;if(second>=-1&&best-second<margin)return AMBIGUOUS;return output(s.rows[idx],v,cap,n);
}
}
