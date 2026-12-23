#include <hip/hip_runtime.h>
#include <sys/mman.h>
#include <sstream>
#include <sys/syscall.h>
#include <linux/mempolicy.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#define OK(x) do { hipError_t e=(x); if(e!=hipSuccess) { std::fprintf(stderr,"FAIL %s:%d %s: %s (%d)\n",__FILE__,__LINE__,#x,hipGetErrorString(e),int(e)); std::exit(1); } } while(0)
#define REQUIRE(x) do { if(!(x)) { std::fprintf(stderr,"FAIL %s:%d %s\n",__FILE__,__LINE__,#x); std::exit(1); } } while(0)
constexpr int C=32, BUDGET=2048, RATIO=4, K=BUDGET+RATIO-1, Q=3*K, HOT=6160, HASH=32768, W=256;
static_assert(K==2051 && Q==6153 && Q<=HOT);
#ifndef STAGE8P8_BATCH
#error "missing qualified batch compile definition"
#endif
constexpr int MAX_BATCH=STAGE8P8_BATCH;
static_assert(MAX_BATCH==8192 || MAX_BATCH==16384 || MAX_BATCH==32768 || MAX_BATCH==65536);
static_assert(int64_t(MAX_BATCH)*K < 2147483647LL);
constexpr uint64_t CHUNK=256ULL<<20, RPC=CHUNK/1024, MAX_BYTES=17448304640ULL;
static_assert(HASH>2*(HOT+Q));
using Clock=std::chrono::steady_clock;
__device__ unsigned bucket(int row) { unsigned x=unsigned(row); x^=x>>16; x*=0x7feb352du; x^=x>>15; x*=0x846ca68bu; x^=x>>16; return x&(HASH-1); }
// All hash entries are rebuilt from persistent slot ownership each step. This avoids
// tombstones, preserves hits, and handles duplicate selections across MTP queries.
__device__ int find_or_insert(int* keys,int row) {
  unsigned i=bucket(row);
  for(int n=0;n<HASH;n++,i=(i+1)&(HASH-1)) {
    int old=atomicCAS(keys+i,-1,row);
    if(old==-1||old==row) return int(i);
  }
  return -1;
}
// Physical-row versions make writes invalidate all aliases, including other
// request slots that held the same physical page. All kernels use one stream.
__global__ void invalidate(int* slots,const uint32_t* versions,const uint32_t* slot_versions) {
  int r=blockIdx.x; int* own=slots+r*HOT;
  for(int s=threadIdx.x;s<HOT;s+=blockDim.x)
    if(own[s]>=0 && versions[own[s]]!=slot_versions[r*HOT+s]) own[s]=-1;
}
__global__ void resolve(const int* ids,int* slots,int* keys,int* vals,int* protect,
                        int* available,int* output,int* miss_rows,int* miss_slots,
                        int* counts,int* errors,const uint32_t* versions,uint32_t* slot_versions,uint64_t nrows) {
  int r=blockIdx.x,t=threadIdx.x;
  ids+=r*Q; slots+=r*HOT; keys+=r*HASH; vals+=r*HASH; protect+=r*HOT;
  available+=r*HOT; output+=r*Q; miss_rows+=r*Q; miss_slots+=r*Q;
  __shared__ int empty_n,evict_n,miss_n;
  if(!t) { empty_n=0;evict_n=0;miss_n=0; }
  for(int i=t;i<HASH;i+=blockDim.x) {keys[i]=-1;vals[i]=-1;}
  for(int i=t;i<HOT;i+=blockDim.x) protect[i]=0;
  __syncthreads();
  // 1. Build the map from the existing, valid hot rows.
  for(int s=t;s<HOT;s+=blockDim.x) if(slots[s]>=0) {
    int h=find_or_insert(keys,slots[s]);
    if(h<0) atomicAdd(errors+r,1); else vals[h]=s;
  }
  __syncthreads();
  // 2. Resolve all three queries together; protect every hit before any eviction.
  for(int i=t;i<Q;i+=blockDim.x) {
    int row=ids[i]; output[i]=-1;
    if(row<0) continue;
    if(uint64_t(row)>=nrows || versions[row]==0) {atomicAdd(errors+r,1);continue;}
    int h=find_or_insert(keys,row);
    if(h<0) { atomicAdd(errors+r,1);continue; }
    output[i]=h; int s=vals[h];
    if(s>=0) atomicExch(protect+s,1);
  }
  __syncthreads();
  // 3. Empty slots first, then unprotected occupied slots. Replacement is a
  // correctness-first policy, not LRU; the latter will be qualified separately.
  for(int s=t;s<HOT;s+=blockDim.x) if(!protect[s]) {
    if(slots[s]<0) available[atomicAdd(&empty_n,1)]=s;
    else available[HOT-1-atomicAdd(&evict_n,1)]=s;
  }
  __syncthreads();
  // 4. Assign one slot per UNIQUE miss. No protected slot can be overwritten.
  for(int h=t;h<HASH;h+=blockDim.x) if(keys[h]>=0 && vals[h]<0) {
    int n=atomicAdd(&miss_n,1);
    if(n>=Q || n>=empty_n+evict_n) {atomicAdd(errors+r,1);continue;}
    int s=available[n<empty_n?n:HOT-1-(n-empty_n)];
    slots[s]=keys[h]; slot_versions[r*HOT+s]=versions[keys[h]]; vals[h]=s; miss_rows[n]=keys[h];miss_slots[n]=s;
  }
  __syncthreads();
  // 5. All duplicate query entries resolve to the same resident slot.
  for(int i=t;i<Q;i+=blockDim.x) if(output[i]>=0) output[i]=vals[output[i]];
  if(!t) counts[r]=miss_n;
}
__global__ void gather_misses(uint32_t* const* mapped,const int* miss_rows,
                              const int* miss_slots,const int* counts,uint32_t* hot,uint64_t nrows) {
  int r=blockIdx.y,j=threadIdx.x;
  // Fixed launch geometry, with blocks looping over actual misses only.
  // An all-hit step does not launch 153,600 idle blocks.
  for(int i=blockIdx.x;i<counts[r] && i<Q;i+=gridDim.x) {
    int row=miss_rows[r*Q+i],s=miss_slots[r*Q+i];
    if(row<0 || uint64_t(row)>=nrows || s<0 || s>=HOT) continue;
    hot[(uint64_t(r)*HOT+s)*W+j]=mapped[uint64_t(row)/RPC][(uint64_t(row)%RPC)*W+j];
  }
}
// Write-through mirror of real resident BF16 K/V after QSA's existing writer.
// Source strides are measured in uint32 words (two BF16 values).
__global__ void mirror_rows(const uint32_t* src,uint32_t* const* mapped,
                            const int* rows,uint64_t nrows,int page,
                            uint64_t stride_block,uint64_t stride_token,
                            uint32_t* versions,int* error) {
  int row=rows[blockIdx.x]; int t=threadIdx.x;
  if(row<0 || uint64_t(row)>=nrows) {if(!t) atomicAdd(error,1);return;}
  uint64_t off=uint64_t(row/page)*stride_block+uint64_t(row%page)*stride_token;
  mapped[uint64_t(row)/RPC][(uint64_t(row)%RPC)*W+t]=src[off+t];
  __threadfence_system(); __syncthreads();
  if(!t) {uint32_t old=atomicAdd(versions+row,1u);if(old==0xffffffffu) atomicAdd(error,1);}
}
// Rank-local C ABI, invoked on the PyTorch caller stream.
struct Pool {
  int dev=-1; uint32_t* host=nullptr; size_t registered=0; uint64_t bytes=0,nrows=0;
  void* reservation=nullptr; size_t reservation_bytes=0;
  uint32_t *versions=nullptr,*slot_versions=nullptr;
  uint32_t** maps=nullptr;
  int *slots=nullptr,*keys=nullptr,*vals=nullptr,*protect=nullptr,*available=nullptr;
  int *mr=nullptr,*ms=nullptr;
};
static int fail(hipError_t e,const char* op) {
  if(e!=hipSuccess) std::fprintf(stderr,"HIP_FAIL %s: %s (%d)\n",op,hipGetErrorString(e),int(e));
  return int(e);
}
#define RET(call) do {auto e=(call);if(e!=hipSuccess)return fail(e,#call);}while(0)
static int destroy(Pool* p) {
  if(!p)return 0;
  int bad=0;
  auto check=[&](hipError_t e,const char* op){if(e!=hipSuccess)bad=fail(e,op);};
  auto set=hipSetDevice(p->dev);if(set!=hipSuccess)return fail(set,"set device before cleanup");
  auto sync=hipDeviceSynchronize();if(sync!=hipSuccess)return fail(sync,"sync before cleanup; process exit reclaims resources");
  for(void* q:{static_cast<void*>(p->maps),static_cast<void*>(p->slots),static_cast<void*>(p->keys),static_cast<void*>(p->vals),static_cast<void*>(p->protect),static_cast<void*>(p->available),static_cast<void*>(p->mr),static_cast<void*>(p->ms),static_cast<void*>(p->versions),static_cast<void*>(p->slot_versions)})
    if(q)check(hipFree(q),"hipFree");
  // Never unmap an unsuccessfully unregistered region; process exit reclaims it.
  bool unregistered=true;
  for(size_t c=p->registered;c>0;c--){auto e=hipHostUnregister(p->host+(c-1)*(CHUNK/4));if(e!=hipSuccess){unregistered=false;check(e,"hipHostUnregister");}}
  if(p->reservation&&unregistered&&munmap(p->reservation,p->reservation_bytes)!=0)bad=-1;
  delete p;return bad;
}
static int init(Pool* p,const char* expected_pci) {
  int n=0,cur=-1;RET(hipGetDeviceCount(&n));RET(hipGetDevice(&cur));
  if(n!=8||cur!=p->dev){std::fprintf(stderr,"Unexpected GPU count/current device %d/%d\n",n,cur);return -1;}
  hipDeviceProp_t prop{};RET(hipGetDeviceProperties(&prop,cur));char pci[32]={};RET(hipDeviceGetPCIBusId(pci,sizeof(pci),cur));
  if(std::strncmp(prop.gcnArchName,"gfx90a",6)||std::strcmp(expected_pci,pci)){std::fprintf(stderr,"GPU identity mismatch: %s %s\n",pci,prop.gcnArchName);return -1;}
  size_t free=0,total=0;RET(hipMemGetInfo(&free,&total));if(free<(4ULL<<30))return -1;
  // Guard pages isolate this backing from adjacent anonymous VMAs. This
  // lets the post-registration audit account for every byte of this pool.
  long pg=sysconf(_SC_PAGESIZE);
  if(pg<=0||p->bytes%uint64_t(pg))return -1;
  constexpr size_t alignment=2ULL<<20;
  if(alignment%size_t(pg))return -1;
  p->reservation_bytes=size_t(p->bytes)+alignment+2*size_t(pg);
  void* addr=mmap(nullptr,p->reservation_bytes,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
  if(addr==MAP_FAILED){std::perror("mmap");return -1;}
  p->reservation=addr;
  uintptr_t inner=(reinterpret_cast<uintptr_t>(addr)+size_t(pg)+alignment-1)&~uintptr_t(alignment-1);
  p->host=reinterpret_cast<uint32_t*>(inner);
  if(mprotect(p->host,p->bytes,PROT_READ|PROT_WRITE)){std::perror("mprotect");return -1;}
  const char* policy=std::getenv("C2O_STAGE8P6_NUMA_POLICY");
  if(!policy)return -1;
  if(std::strcmp(policy,"paired"))return -1;
  constexpr int nodes[8]={2,2,3,3,6,6,7,7};
  std::ifstream numa(std::string("/sys/bus/pci/devices/")+pci+"/numa_node");
  int node=-1;
  if(!(numa>>node)||node!=nodes[p->dev]){std::fprintf(stderr,"NUMA identity mismatch GPU=%d NODE=%d\n",p->dev,node);return -1;}
  const char* text=std::getenv("CAMPAIGN_POOL_NODES");
  if(!text || p->bytes%CHUNK)return -1;
  std::stringstream ss(text);std::string item;std::vector<int> nodeplan;
  while(std::getline(ss,item,',')) {
    int x=std::stoi(item);
    if(x<0||x>7||x/4!=node/4)return -1;
    nodeplan.push_back(x);
  }
  if(nodeplan.size()!=p->bytes/CHUNK)return -1;
  if(madvise(p->host,p->bytes,MADV_NOHUGEPAGE)!=0){std::perror("madvise nohuge");return -1;}
  std::vector<uint32_t*> map(p->bytes/CHUNK);
  for(size_t c=0;c<map.size();c++) {
    auto* h=p->host+c*(CHUNK/4);
    unsigned long mask=1UL<<nodeplan[c];
    if(syscall(SYS_mbind,h,size_t(CHUNK),MPOL_BIND|MPOL_F_STATIC_NODES,&mask,sizeof(mask)*8,0UL)) {
      std::perror("campaign mbind");return -1;
    }
    std::memset(h,0,CHUNK);
    RET(hipHostRegister(h,CHUNK,hipHostRegisterMapped));p->registered++;
    void* d=nullptr;RET(hipHostGetDevicePointer(&d,h,0));map[c]=static_cast<uint32_t*>(d);
    if(c%8==0)std::fprintf(stderr,"CAPACITY_REGISTER rank=%d segment=%zu/%zu\n",p->dev,c+1,map.size());
  }
  RET(hipMalloc(reinterpret_cast<void**>(&p->maps),map.size()*sizeof(void*)));
  RET(hipMemcpy(p->maps,map.data(),map.size()*sizeof(void*),hipMemcpyHostToDevice));
  RET(hipMalloc(reinterpret_cast<void**>(&p->slots),C*HOT*sizeof(int)));
  RET(hipMalloc(reinterpret_cast<void**>(&p->keys),C*HASH*sizeof(int)));
  RET(hipMalloc(reinterpret_cast<void**>(&p->vals),C*HASH*sizeof(int)));
  RET(hipMalloc(reinterpret_cast<void**>(&p->protect),C*HOT*sizeof(int)));
  RET(hipMalloc(reinterpret_cast<void**>(&p->available),C*HOT*sizeof(int)));
  RET(hipMalloc(reinterpret_cast<void**>(&p->mr),C*Q*sizeof(int)));
  RET(hipMalloc(reinterpret_cast<void**>(&p->ms),C*Q*sizeof(int)));
  RET(hipMalloc(reinterpret_cast<void**>(&p->versions),p->nrows*sizeof(uint32_t)));
  RET(hipMalloc(reinterpret_cast<void**>(&p->slot_versions),C*HOT*sizeof(uint32_t)));
  RET(hipMemset(p->versions,0,p->nrows*sizeof(uint32_t)));
  RET(hipMemset(p->slot_versions,0,C*HOT*sizeof(uint32_t)));
  RET(hipMemset(p->slots,0xff,C*HOT*sizeof(int)));
  return 0;
}
extern "C" int stage6_create(int gpu,const char* pci,uint64_t rows,void** out) {
  if(!out||!pci||gpu<0||gpu>=8||!rows||rows>MAX_BYTES/1024)return -1;
  *out=nullptr;Pool* p=nullptr;
  try {p=new Pool;p->dev=gpu;p->nrows=rows;p->bytes=((rows*1024+CHUNK-1)/CHUNK)*CHUNK;int rc=init(p,pci);if(rc){destroy(p);return rc;}*out=p;return 0;}
  catch(const std::exception& e){std::fprintf(stderr,"create: %s\n",e.what());destroy(p);return -1;}
}
extern "C" int stage6_destroy(void* pool){return destroy(static_cast<Pool*>(pool));}
extern "C" int stage8p6_host_range(void* pool,uint64_t* base,uint64_t* bytes){
  auto* p=static_cast<Pool*>(pool);if(!p||!p->host||!base||!bytes)return -1;
  *base=uint64_t(reinterpret_cast<uintptr_t>(p->host));*bytes=p->bytes;return 0;
}
extern "C" int stage6_mirror(void* pool,const uint32_t* src,const int* rows,int count,
                            int page,uint64_t stride_block,uint64_t stride_token,
                            int* error,void* stream_ptr) {
  auto* p=static_cast<Pool*>(pool);
  if(!p||!src||!rows||!error||count<0||page<=0||stride_token<W||stride_block<W)return -1;
  auto stream=reinterpret_cast<hipStream_t>(stream_ptr);
  RET(hipMemsetAsync(error,0,sizeof(int),stream));
  if(count) {hipLaunchKernelGGL(mirror_rows,dim3(count),dim3(W),0,stream,src,p->maps,rows,p->nrows,page,stride_block,stride_token,p->versions,error);RET(hipGetLastError());}
  return 0;
}
extern "C" int stage6_run(void* pool,const int* ids,int* output,int* counts,
                          int* errors,uint32_t* hot,void* stream_ptr) {
  auto* p=static_cast<Pool*>(pool);if(!p||!ids||!output||!counts||!errors||!hot)return -1;
  auto stream=reinterpret_cast<hipStream_t>(stream_ptr);
  RET(hipMemsetAsync(errors,0,C*sizeof(int),stream));
  hipLaunchKernelGGL(invalidate,dim3(C),dim3(256),0,stream,p->slots,p->versions,p->slot_versions);RET(hipGetLastError());
  hipLaunchKernelGGL(resolve,dim3(C),dim3(256),0,stream,ids,p->slots,p->keys,p->vals,p->protect,p->available,output,p->mr,p->ms,counts,errors,p->versions,p->slot_versions,p->nrows);RET(hipGetLastError());
  hipLaunchKernelGGL(gather_misses,dim3(64,C),dim3(W),0,stream,p->maps,p->mr,p->ms,counts,hot,p->nrows);RET(hipGetLastError());
  return 0;
}
// Full-prefill gather: one compact destination row per unique physical row.
__global__ void stage7_collect(uint32_t* const* maps,const int* rows,int n,
    uint32_t* dst,uint64_t capacity,const uint32_t* versions,int* error){
  int i=blockIdx.x,t=threadIdx.x;if(i>=n)return;int row=rows[i];
  if(row<0||uint64_t(row)>=capacity||versions[row]==0){if(!t)atomicAdd(error,1);return;}
  dst[uint64_t(i)*W+t]=maps[uint64_t(row)/RPC][(uint64_t(row)%RPC)*W+t];
}
// The fused preparation kernel writes dense current-step staging rows only.
// Copy row i to its original physical scheduler slot; preserve row versions.
__global__ void stage7_publish_rows(const uint32_t* src,uint32_t* const* maps,
    const int* dest,int n,uint64_t capacity,uint32_t* versions,int* error){
  int i=blockIdx.x,t=threadIdx.x;if(i>=n)return;int row=dest[i];if(row==-1)return;
  if(row<0||uint64_t(row)>=capacity){if(!t)atomicAdd(error,1);return;}
  maps[uint64_t(row)/RPC][(uint64_t(row)%RPC)*W+t]=src[uint64_t(i)*W+t];
  __threadfence_system();__syncthreads();
  if(!t){uint32_t old=atomicAdd(versions+row,1u);if(old==0xffffffffu)atomicAdd(error,1);}
}
__global__ void stage7b_reset_pages(uint32_t* versions,const int* pages,int n,int page,uint64_t rows,int* error){
 int b=blockIdx.x; if(b>=n)return;int pg=pages[b];uint64_t off=uint64_t(pg)*page;
 if(pg<0||off+page>rows){if(!threadIdx.x)atomicAdd(error,1);return;}
 for(int i=threadIdx.x;i<page;i+=blockDim.x)versions[off+i]=0;
}
__global__ void stage7b_reset_slots(int* slots,const int* pages,int n,int page){
 int r=blockIdx.x;
 for(int s=threadIdx.x;s<HOT;s+=blockDim.x){int key=slots[r*HOT+s];if(key<0)continue;
  int pg=key/page;for(int i=0;i<n;i++)if(pg==pages[i]){slots[r*HOT+s]=-1;break;}}
}
extern "C" int stage7b_reset(void* pool,const int* pages,int n,int page,int* error,void* sp){
 auto* p=static_cast<Pool*>(pool);if(!p||!pages||!error||n<=0||page<=0)return -1;
 auto st=reinterpret_cast<hipStream_t>(sp);RET(hipMemsetAsync(error,0,sizeof(int),st));
 hipLaunchKernelGGL(stage7b_reset_slots,dim3(C),dim3(W),0,st,p->slots,pages,n,page);RET(hipGetLastError());
 hipLaunchKernelGGL(stage7b_reset_pages,dim3(n),dim3(W),0,st,p->versions,pages,n,page,p->nrows,error);RET(hipGetLastError());return 0;
}
extern "C" int stage7_gather(void* pool,const int* rows,int n,uint32_t* dst,int* error,void* sp){
 auto* p=static_cast<Pool*>(pool);if(!p||!rows||!dst||!error||n<0||n>2162688)return -1;
 auto st=reinterpret_cast<hipStream_t>(sp);RET(hipMemsetAsync(error,0,sizeof(int),st));
 if(n){hipLaunchKernelGGL(stage7_collect,dim3(n),dim3(W),0,st,p->maps,rows,n,dst,p->nrows,p->versions,error);RET(hipGetLastError());}return 0;
}
extern "C" int stage7_publish(void* pool,const uint32_t* src,const int* rows,int n,int* error,void* sp){
 auto* p=static_cast<Pool*>(pool);if(!p||!rows||!src||!error||n<0||n>MAX_BATCH)return -1;
 auto st=reinterpret_cast<hipStream_t>(sp);RET(hipMemsetAsync(error,0,sizeof(int),st));
 if(n){hipLaunchKernelGGL(stage7_publish_rows,dim3(n),dim3(W),0,st,src,p->maps,rows,n,p->nrows,p->versions,error);RET(hipGetLastError());}return 0;
}
// Stage 8P3: independent versioned prefill row cache. A direct-mapped slot
// may be shared by many rows. All reads complete before any slot is replaced.
constexpr int PF_CAP=32768;
static_assert((PF_CAP & (PF_CAP-1))==0);
__global__ void stage8p3_collect(uint32_t* const* maps,const int* rows,int n,
    uint32_t* dst,uint64_t capacity,const uint32_t* versions,
    const uint32_t* cache,const int* tags,const uint32_t* cached_versions,
    int* winners,int* flags,int* error) {
  int i=blockIdx.x,t=threadIdx.x;if(i>=n)return;
  int row=rows[i];
  if(row<0 || uint64_t(row)>=capacity) {if(!t){flags[i]=1;atomicAdd(error,1);}return;}
  uint32_t version=versions[row];
  if(!version) {if(!t){flags[i]=1;atomicAdd(error,1);}return;}
  int slot=row&(PF_CAP-1);
  bool hit=tags[slot]==row && cached_versions[slot]==version;
  if(hit) dst[uint64_t(i)*W+t]=cache[uint64_t(slot)*W+t];
  else dst[uint64_t(i)*W+t]=maps[uint64_t(row)/RPC][(uint64_t(row)%RPC)*W+t];
  if(!t) {flags[i]=hit?0:1;if(!hit)atomicMax(winners+slot,i);}
}
__global__ void stage8p3_fill(const int* rows,int n,const uint32_t* src,
    uint64_t capacity,const uint32_t* versions,uint32_t* cache,int* tags,
    uint32_t* cached_versions,const int* winners) {
  int i=blockIdx.x,t=threadIdx.x;if(i>=n)return;
  int row=rows[i];if(row<0 || uint64_t(row)>=capacity)return;
  int slot=row&(PF_CAP-1);
  if(winners[slot]!=i)return;
  uint32_t version=versions[row];if(!version)return;
  cache[uint64_t(slot)*W+t]=src[uint64_t(i)*W+t];
  __syncthreads();
  if(!t){cached_versions[slot]=version;tags[slot]=row;}
}
__global__ void stage8p3_invalidate_pages(const int* pages,int n,int page,
    uint64_t capacity,int* tags) {
  int b=blockIdx.x;if(b>=n)return;int pg=pages[b];
  if(pg<0)return;uint64_t off=uint64_t(pg)*page;
  if(off+page>capacity)return;
  for(int t=threadIdx.x;t<page;t+=blockDim.x){
    int row=int(off+t);atomicCAS(tags+(row&(PF_CAP-1)),row,-1);
  }
}
extern "C" int stage8p3_gather(void* pool,const int* rows,int n,uint32_t* dst,
    uint32_t* cache,int* tags,uint32_t* cached_versions,int* winners,int* flags,
    int* error,void* sp) {
  auto* p=static_cast<Pool*>(pool);
  if(!p||!rows||!dst||!cache||!tags||!cached_versions||!winners||!flags||!error||n<=0||n>2162688)return -1;
  auto st=reinterpret_cast<hipStream_t>(sp);
  RET(hipMemsetAsync(error,0,sizeof(int),st));
  RET(hipMemsetAsync(winners,0xff,PF_CAP*sizeof(int),st));
  hipLaunchKernelGGL(stage8p3_collect,dim3(n),dim3(W),0,st,p->maps,rows,n,dst,p->nrows,p->versions,cache,tags,cached_versions,winners,flags,error);RET(hipGetLastError());
  hipLaunchKernelGGL(stage8p3_fill,dim3(n),dim3(W),0,st,rows,n,dst,p->nrows,p->versions,cache,tags,cached_versions,winners);RET(hipGetLastError());
  return 0;
}
extern "C" int stage8p3_invalidate(void* pool,const int* pages,int n,int page,
    int* tags,void* sp) {
  auto* p=static_cast<Pool*>(pool);if(!p||!pages||!tags||n<=0||page<=0)return -1;
  auto st=reinterpret_cast<hipStream_t>(sp);
  hipLaunchKernelGGL(stage8p3_invalidate_pages,dim3(n),dim3(W),0,st,pages,n,page,p->nrows,tags);RET(hipGetLastError());return 0;
}

// Stage 8P4. Exact sorted union of physical rows, without sorting N*K items.
// Each phase runs on the caller stream; errors prevent the caller from using
// output. No kernel accesses outside bounded storage, even on invalid input.
constexpr int IX_TILE=256, IX_MAX_ROWS=2162688;
__global__ void ix_mark(const int* sel,const int* table,const int* req,
    int n,int tr,int tc,int page,uint64_t s0,uint64_t s1,uint64_t t0,
    uint64_t t1,uint64_t r0,uint64_t capacity,int* marks,int* remap,int* status) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n*K)return;
  int q=i/K,k=i%K,r=req[uint64_t(q)*r0],x=sel[uint64_t(q)*s0+uint64_t(k)*s1];
  remap[i]=-1;
  if(r<0||r>=C||r>=tr||x<-1){atomicExch(status,1);return;}
  if(x==-1)return;
  int lp=x/page;if(lp>=tc){atomicExch(status,1);return;}
  int pg=table[uint64_t(r)*t0+uint64_t(lp)*t1];
  if(pg<0){atomicExch(status,1);return;}
  uint64_t row=uint64_t(pg)*page+uint64_t(x%page);
  if(row>=capacity){atomicExch(status,1);return;}
  remap[i]=int(row);atomicExch(marks+row,1);
}
__global__ void ix_rank_tiles(int* marks,int capacity,int* counts) {
  int t=threadIdx.x,i=blockIdx.x*IX_TILE+t;
  int flag=i<capacity && marks[i]!=0;
  // gfx90a wave ballots; also valid for wave32. All lanes participate.
  unsigned long long ballot=__ballot(flag);
  int lane=t%warpSize,wave=t/warpSize;
  __shared__ int wave_counts[IX_TILE];
  if(lane==0)wave_counts[wave]=__popcll(ballot);
  __syncthreads();
  int before=0;for(int w=0;w<wave;w++)before+=wave_counts[w];
  if(flag)marks[i]=before+__popcll(ballot&((1ULL<<lane)-1ULL))+1;
  if(t==0){int sum=0;for(int w=0;w<IX_TILE/warpSize;w++)sum+=wave_counts[w];counts[blockIdx.x]=sum;}
}
__global__ void ix_scan_tiles(const int* counts,int tiles,int* offsets,int limit,int* status) {
  int t=threadIdx.x,chunk=(tiles+IX_TILE-1)/IX_TILE;
  int lo=t*chunk,hi=min(lo+chunk,tiles),sum=0;
  for(int i=lo;i<hi;i++)sum+=counts[i];
  __shared__ int scan[IX_TILE];scan[t]=sum;__syncthreads();
  for(int step=1;step<IX_TILE;step*=2){
    int prior=t>=step?scan[t-step]:0;__syncthreads();
    scan[t]+=prior;__syncthreads();
  }
  int acc=t?scan[t-1]:0;
  for(int i=lo;i<hi;i++){offsets[i]=acc;acc+=counts[i];}
  if(t==0){int total=scan[IX_TILE-1];status[1]=total;if(total>limit)atomicExch(status,2);}
}
__global__ void ix_scatter(int* marks,int capacity,const int* offsets,int* rows,int limit) {
  int i=blockIdx.x*IX_TILE+threadIdx.x;if(i>=capacity)return;
  int local=marks[i];if(!local)return;
  int dst=offsets[blockIdx.x]+local-1;
  marks[i]=dst+1;if(dst<limit)rows[dst]=i;
}
__global__ void ix_remap(int* remap,int n,const int* marks,int limit,int* status) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
  int row=remap[i];if(row<0)return;
  int idx=marks[row]-1;
  if(idx<0||idx>=limit){remap[i]=-1;atomicExch(status,3);return;}
  remap[i]=idx;
}
extern "C" int stage8p4_compact(void* pool,const int* selected,const int* table,
    const int* req,int n,int tr,int tc,int page,uint64_t s0,uint64_t s1,
    uint64_t t0,uint64_t t1,uint64_t r0,int* marks,int* counts,int* offsets,
    int* rows,int* remap,int* status,int limit,void* sp) {
  auto* p=static_cast<Pool*>(pool);
  if(!p||!selected||!table||!req||!marks||!counts||!offsets||!rows||!remap||!status||
     n<=0||n>MAX_BATCH||tr<=0||tc<=0||page!=400||!p->nrows||p->nrows>MAX_BYTES/1024||
     limit<=0||limit>IX_MAX_ROWS)return -1;
  int capacity=int(p->nrows),tiles=(capacity+IX_TILE-1)/IX_TILE,inputs=n*K;
  auto st=reinterpret_cast<hipStream_t>(sp);
  RET(hipMemsetAsync(status,0,2*sizeof(int),st));
  RET(hipMemsetAsync(marks,0,size_t(capacity)*sizeof(int),st));
  hipLaunchKernelGGL(ix_mark,dim3((inputs+IX_TILE-1)/IX_TILE),dim3(IX_TILE),0,st,selected,table,req,n,tr,tc,page,s0,s1,t0,t1,r0,p->nrows,marks,remap,status);RET(hipGetLastError());
  hipLaunchKernelGGL(ix_rank_tiles,dim3(tiles),dim3(IX_TILE),0,st,marks,capacity,counts);RET(hipGetLastError());
  hipLaunchKernelGGL(ix_scan_tiles,dim3(1),dim3(IX_TILE),0,st,counts,tiles,offsets,limit,status);RET(hipGetLastError());
  hipLaunchKernelGGL(ix_scatter,dim3(tiles),dim3(IX_TILE),0,st,marks,capacity,offsets,rows,limit);RET(hipGetLastError());
  hipLaunchKernelGGL(ix_remap,dim3((inputs+IX_TILE-1)/IX_TILE),dim3(IX_TILE),0,st,remap,inputs,marks,limit,status);RET(hipGetLastError());
  return 0;
}
// Stage 8P5: validate the entire batch before any mapped host payload writes.
// The validation and guarded publish kernels run in order on the caller stream.
// All error bits are sticky within this operation. Only the validation kernel
// modifies status; consequently any error prevents every publication block.
constexpr int PW_HASH=4*MAX_BATCH;
static_assert(PW_HASH>=4*MAX_BATCH && (PW_HASH&(PW_HASH-1))==0);
__global__ void pw_validate(const int64_t* pending,const int64_t* actual,int n,
    uint64_t capacity,const uint32_t* versions,int* seen,unsigned* error) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
  int64_t a=pending[i],b=actual[i];
  if(a!=b){atomicOr(error,1u);return;}
  if(a==-1)return;
  if(a<0||uint64_t(a)>=capacity){atomicOr(error,2u);return;}
  int row=int(a);
  if(versions[row]==0xffffffffu){atomicOr(error,8u);return;}
  unsigned h=unsigned(row);h^=h>>16;h*=0x7feb352du;h^=h>>15;h*=0x846ca68bu;h^=h>>16;h&=(PW_HASH-1);
  for(int k=0;k<PW_HASH;k++,h=(h+1)&(PW_HASH-1)){
    int old=atomicCAS(seen+h,-1,row);
    if(old==-1)return;
    if(old==row){atomicOr(error,4u);return;}
  }
  atomicOr(error,16u);
}
__global__ void pw_publish(const uint32_t* src,uint32_t* const* maps,
    const int64_t* rows,int n,uint32_t* versions,const unsigned* error){
  int i=blockIdx.x,t=threadIdx.x;
  if(i>=n||*error)return;
  int64_t row=rows[i];if(row==-1)return;
  // The completed validation kernel proved row bounds, uniqueness and
  // non-overflowing versions. No concurrent writer is allowed by the caller.
  maps[uint64_t(row)/RPC][(uint64_t(row)%RPC)*W+t]=src[uint64_t(i)*W+t];
  __threadfence_system();__syncthreads();
  if(!t)atomicAdd(versions+row,1u);
}
extern "C" int stage8p5_checked_publish(void* pool,const uint32_t* src,
    const int64_t* pending,const int64_t* actual,int n,int* seen,unsigned* error,void* sp){
  auto* p=static_cast<Pool*>(pool);
  if(!p||!src||!pending||!actual||!seen||!error||n<=0||n>MAX_BATCH||
     !p->nrows||p->nrows>MAX_BYTES/1024)return -1;
  auto st=reinterpret_cast<hipStream_t>(sp);
  RET(hipMemsetAsync(error,0,sizeof(unsigned),st));
  RET(hipMemsetAsync(seen,0xff,PW_HASH*sizeof(int),st));
  hipLaunchKernelGGL(pw_validate,dim3((n+255)/256),dim3(256),0,st,pending,actual,n,p->nrows,p->versions,seen,error);RET(hipGetLastError());
  hipLaunchKernelGGL(pw_publish,dim3(n),dim3(W),0,st,src,p->maps,pending,n,p->versions,error);RET(hipGetLastError());
  return 0;
}


// Stage 8PC2-B1: mapped-host page clone primitive. Only fresh destination
// pages are permitted. The existing stage7b reset must run first, including
// invalidation of both GPU gather caches. Invalid source rows remain invalid.
__global__ void pc2_validate_copy(const uint32_t* versions, int src, int dst,
                                  int page, int* error) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=page)return;
  if(versions[uint64_t(dst)*page+i]!=0)atomicOr(error,1);
  if(i==0 && versions[uint64_t(src)*page]==0)atomicOr(error,2);
}
__global__ void pc2_clone_page(uint32_t* const* maps,uint32_t* versions,
                                int src,int dst,int page,const int* error) {
  if(*error)return;
  int i=blockIdx.x,t=threadIdx.x;
  uint64_t a=uint64_t(src)*page+i,b=uint64_t(dst)*page+i;
  uint32_t v=versions[a];
  maps[b/RPC][(b%RPC)*W+t]=v?maps[a/RPC][(a%RPC)*W+t]:0u;
  __threadfence_system();__syncthreads();
  if(!t)versions[b]=v?1u:0u;
}
extern "C" int stage8pc2_copy_page(void* pool,int src,int dst,int page,int* error,void* sp) {
  auto* p=static_cast<Pool*>(pool);
  if(!p||!error||page!=400||src<=0||dst<=0||src==dst||
     (uint64_t(src)+1)*page>p->nrows||(uint64_t(dst)+1)*page>p->nrows)return -1;
  auto st=reinterpret_cast<hipStream_t>(sp);
  RET(hipMemsetAsync(error,0,sizeof(int),st));
  hipLaunchKernelGGL(pc2_validate_copy,dim3((page+255)/256),dim3(256),0,st,p->versions,src,dst,page,error);RET(hipGetLastError());
  hipLaunchKernelGGL(pc2_clone_page,dim3(page),dim3(W),0,st,p->maps,p->versions,src,dst,page,error);RET(hipGetLastError());
  return 0;
}
// Test-only inspection; does not alter the version table.
extern "C" int stage8pc2_read_versions(void* pool,int pg,int page,uint32_t* out,void* sp) {
  auto* p=static_cast<Pool*>(pool);
  if(!p||!out||page!=400||pg<=0||(uint64_t(pg)+1)*page>p->nrows)return -1;
  auto st=reinterpret_cast<hipStream_t>(sp);
  RET(hipMemcpyAsync(out,p->versions+uint64_t(pg)*page,page*sizeof(uint32_t),hipMemcpyDeviceToDevice,st));
  return 0;
}
