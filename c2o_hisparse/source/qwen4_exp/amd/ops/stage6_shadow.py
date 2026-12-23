"""Experimental eager-mode shadow validator. Not a production KV backend."""
import atexit
import ctypes as ct
import json
import os
from pathlib import Path
import time

import torch

C, M, BUDGET, RATIO, HOT, D = 32, 3, 2048, 4, 6160, 256
K = BUDGET + RATIO - 1
assert K == 2051 and M*K == 6153 and M*K <= HOT
HOT_PAGE = 16  # Independent of the scheduler/source page size (e.g. 400).
assert HOT % HOT_PAGE == 0
PCI = ('0000:31:00.0','0000:34:00.0','0000:11:00.0','0000:14:00.0',
       '0000:ae:00.0','0000:b3:00.0','0000:8e:00.0','0000:93:00.0')
P = ct.c_void_p
WORK = Path(os.environ['C2O_HISPARSE_STAGE6_WORK'])
MODE = os.environ.get('C2O_HISPARSE_STAGE6_LAYERS','one')
STATES = {}
LIB = None


def require(ok, message):
    if not ok:
        raise RuntimeError('STAGE6: ' + message)


def check(rc, what):
    require(rc == 0, f'{what}: native error {rc}')


def ptr(t):
    return P(t.data_ptr())


def stream(device):
    return P(torch.cuda.current_stream(device).cuda_stream)


def load_lib():
    global LIB
    if LIB is None:
        LIB = ct.CDLL(str(WORK / 'libstage6.so'))
        LIB.stage6_create.argtypes = [ct.c_int, ct.c_char_p, ct.c_uint64, ct.POINTER(P)]
        LIB.stage6_destroy.argtypes = [P]
        LIB.stage6_mirror.argtypes = [P,P,P,ct.c_int,ct.c_int,ct.c_uint64,ct.c_uint64,P,P]
        LIB.stage6_run.argtypes = [P]*7
        for name in ('create','destroy','mirror','run'):
            getattr(LIB,'stage6_'+name).restype = ct.c_int
    return LIB


def record(rank, event, **fields):
    data = dict(event=event, rank=rank, pid=os.getpid(), **fields)
    with (WORK / f'rank-{rank}.jsonl').open('a') as f:
        f.write(json.dumps(data, sort_keys=True, allow_nan=False) + '\n')
    if event not in ('step','stage7_step'):
        print('STAGE6', json.dumps(data, sort_keys=True), flush=True)


class State:
    def __init__(self, merged, name):
        self.device = (torch.device('cuda',torch.cuda.current_device()) if merged.device.type=='meta' else merged.device)
        self.rank = torch.cuda.current_device()
        self.name = name
        require(self.device.index == self.rank, 'current GPU mismatch')
        self.pages, self.page, _, _ = merged.shape
        self.rows = self.pages*self.page
        require(0 < self.rows <= 17039360, '11B: layer exceeds 10 GiB qualification cap')
        self.cache_ptr = merged.data_ptr()
        self.cache_stride = merged.stride()
        self.lib = load_lib()
        self.handle = P()
        from capacity_runtime import pool_create
        check(pool_create(self.lib,self.rank,PCI[self.rank].encode(),self.rows,ct.byref(self.handle),name),'pool create')
        try:
            from .stage8p6_numa import audit_pool
            self.numa_audit=audit_pool(self.lib,self.handle,self.rank,'paired',name=self.name)
            self.ids = torch.full((C,M,K), -1, device=self.device, dtype=torch.int32)
            self.slots = torch.empty_like(self.ids)
            self.counts = torch.empty(C, device=self.device, dtype=torch.int32)
            self.errors = torch.empty_like(self.counts)
            self.write_error = torch.empty(1, device=self.device, dtype=torch.int32)
            self.hot = torch.empty((C,HOT,2*D), dtype=torch.bfloat16, device=self.device)
            # Native residency slots are flat within each request. The QSA
            # attention operator interprets these using the hot tensor's own
            # page size, not the original scheduler block size.
            hot_pages = self.hot.view(-1,HOT_PAGE,1,2*D)
            self.hot_k,self.hot_v = hot_pages.split(D,dim=-1)
            self.hot_table = torch.arange(C*HOT//HOT_PAGE,device=self.device,dtype=torch.int32).view(C,-1)
            self.steps = 0
        except BaseException:
            self.close()
            raise
        record(self.rank,'pool',layer=name,rows=self.rows,page=self.page,hot_page=HOT_PAGE,
               host_bytes=((self.rows*1024+(256<<20)-1)//(256<<20))*(256<<20),**self.numa_audit)

    def close(self):
        if self.handle:
            handle,self.handle = self.handle,P()
            rc=self.lib.stage6_destroy(handle)
            if rc:
                print(f'STAGE6 cleanup failed rank={self.rank} layer={self.name} rc={rc}; process exit required',flush=True)
            return rc
        return 0


def cleanup():
    for state in list(STATES.values()):
        try:
            state.close()
        except Exception as e:
            print(f'STAGE6 cleanup: {e}',flush=True)


atexit.register(cleanup)


@torch.inference_mode()
def shadow(layer, query, merged, key_cache, value_cache, selected,
           block_table, token_to_req, slot_mapping, output):
    # Activated only after LLM constructor/profile/warmup completes.
    if not (WORK/'ARMED').is_file():
        return
    require(MODE in ('one','all'),'invalid layer mode')
    name = str(layer.layer_name)
    if MODE == 'one' and STATES and name not in STATES:
        return
    require(not torch.cuda.is_current_stream_capturing(), 'stage6 requires eager execution')
    require(torch.version.hip is not None and torch.cuda.device_count()==8, 'unexpected GPU platform')
    require(merged.ndim==4 and merged.shape[2:]==(1,2*D), f'unsupported main KV shape {tuple(merged.shape)}')
    require(merged.dtype==query.dtype==torch.bfloat16 and merged.stride(-1)==1,
            'requires BF16 contiguous row payload')
    require(merged.data_ptr()%4==0 and merged.stride(0)%2==0 and merged.stride(1)%2==0,
            'unaligned KV row')
    require(merged.stride(1)>=2*D and merged.stride(0)>=merged.shape[1]*merged.stride(1), 'overlapping KV row layout')
    require(merged.shape[1]>0 and HOT%HOT_PAGE==0,
            f'invalid source/hot page sizes: {merged.shape[1]}/{HOT_PAGE}')
    n = query.shape[0]
    require(query.shape[1:]==(3,D), f'unexpected TP8 Q shape {tuple(query.shape)}')
    require(selected.ndim==2 and selected.shape[0]==n and 0<selected.shape[1]<=K,
            f'invalid QSA selections {tuple(selected.shape)}; expected rows={n} and width<= {K}')
    require(selected.dtype==block_table.dtype==token_to_req.dtype==torch.int32,
            'QSA metadata dtype mismatch')
    require(block_table.ndim==2 and block_table.shape[0]>0 and block_table.shape[1]>0,
            'invalid block table')
    require(token_to_req.shape==(n,) and slot_mapping.numel()>=n, 'metadata length mismatch')
    require(slot_mapping.dtype in (torch.int32,torch.int64),'slot mapping dtype mismatch')
    require(all(t.device==merged.device for t in (query,key_cache,value_cache,selected,block_table,token_to_req,slot_mapping,output)),
            'cross-device input')
    if name not in STATES:
        require(len(STATES)<13,'more than 13 QSA owners; inspect model')
        STATES[name]=State(merged,name)
    s=STATES[name]
    require(merged.data_ptr()==s.cache_ptr and merged.stride()==s.cache_stride and merged.shape[:2]==(s.pages,s.page),
            'GPU cache storage changed')
    t0=time.monotonic()
    # Baseline has already committed the fused or unfused main K/V write.
    # Mirror each distinct physical row written, then version-invalidate old aliases.
    writes=slot_mapping.flatten()[:n].to(torch.int64)
    require(not ((writes < -1)|(writes >= s.rows)).any().item(), 'invalid write slot')
    writes=torch.unique(writes[writes>=0]).to(torch.int32).contiguous()
    # For an empty write list, the C ABI still requires a non-null pointer.
    write_ptr=ptr(writes) if writes.numel() else ptr(s.counts)
    check(s.lib.stage6_mirror(s.handle,ptr(merged),write_ptr,writes.numel(),s.page,
                              merged.stride(0)//2,merged.stride(1)//2,ptr(s.write_error),stream(s.device)), 'mirror launch')
    require(s.write_error.item()==0,'GPU mapped host write failed')
    # Group by current batch row, not by a presumed stable request ID.
    # Physical versions protect aliases on scheduler compaction and reuse.
    req_cpu=token_to_req.tolist()
    per_req=[[] for _ in range(C)]
    for i,r in enumerate(req_cpu):
        require(0<=r<C and r<block_table.shape[0],f'bad request index {r}')
        per_req[r].append(i)
    chosen=[]; req_ids=[]; query_ids=[]
    for r,rr in enumerate(per_req):
        for j,i in enumerate(rr[-M:]):
            chosen.append(i);req_ids.append(r);query_ids.append(j)
    require(bool(chosen),'no query sample')
    at=torch.tensor(chosen,device=s.device,dtype=torch.long)
    rq=torch.tensor(req_ids,device=s.device,dtype=torch.long)
    qi=torch.tensor(query_ids,device=s.device,dtype=torch.long)
    logical=selected.index_select(0,at).contiguous()
    sample_q=query.index_select(0,at).contiguous()
    sample_req=token_to_req.index_select(0,at).contiguous()
    width=logical.shape[1]
    safe=logical.clamp_min(0).to(torch.int64)
    page_idx=safe//s.page
    physical_page=block_table[rq[:,None],page_idx.clamp_max(block_table.shape[1]-1)]
    valid=(logical>=0)&(page_idx<block_table.shape[1])&(physical_page>=0)&(physical_page<s.pages)
    physical=torch.where(valid,physical_page.to(torch.int64)*s.page+safe%s.page,-1).to(torch.int32)
    s.ids.fill_(-1)
    s.ids[rq,qi,:width]=physical
    check(s.lib.stage6_run(s.handle,ptr(s.ids),ptr(s.slots),ptr(s.counts),ptr(s.errors),
                           ptr(s.hot),stream(s.device)),'residency launch')
    require(not s.errors.any().item(),f'uninitialized/invalid host row or residency error {s.errors.tolist()}')
    slots=s.slots[rq,qi,:width].contiguous()
    require(torch.equal(slots>=0,valid) and not ((slots < -1)|(slots>=HOT)).any().item(), 'bad hot slot mapping')
    # Check the payload itself, including BF16 bit patterns, not just logits.
    safe_physical=physical.clamp_min(0).long()
    reference_rows=merged[safe_physical//s.page,safe_physical%s.page,0]
    hot_rows=s.hot[rq[:,None],slots.clamp_min(0).long()]
    require(torch.equal(reference_rows[valid].contiguous().view(torch.int16),
                        hot_rows[valid].contiguous().view(torch.int16)), 'real model KV bit mismatch')
    del reference_rows,hot_rows
    from .qsa import qsa_sparse_paged_attention
    baseline=qsa_sparse_paged_attention(sample_q,key_cache,value_cache,logical,block_table,sample_req)
    shadow_out=qsa_sparse_paged_attention(sample_q,s.hot_k,s.hot_v,slots,s.hot_table,sample_req)
    require(torch.isfinite(shadow_out).all().item(),'nonfinite shadow attention')
    require(torch.equal(baseline.view(torch.int16),shadow_out.view(torch.int16)),'real model QSA bit mismatch')
    complete=len(chosen)==n
    replaced=False
    if complete:
        # Same shape and operator tuning as the real full-batch output. Only
        # substitute the tested result if it is exactly identical to the baseline.
        original=output.index_select(0,at)
        require(torch.equal(original.view(torch.int16),shadow_out.view(torch.int16)),'real full-batch QSA mismatch')
        output.index_copy_(0,at,shadow_out)
        replaced=True
    unique=sum(int(torch.unique(s.ids[r][s.ids[r]>=0]).numel()) for r in range(C))
    misses=int(s.counts.sum().item())
    require(0<=misses<=unique,'miss count out of bounds')
    torch.cuda.synchronize(s.device)
    s.steps+=1
    record(s.rank,'step',layer=name,step=s.steps,rows=n,sampled=len(chosen),
           requests=sum(bool(rr) for rr in per_req),max_queries=max(map(len,per_req)),
           writes=writes.numel(),unique=unique,misses=misses,replaced=replaced,
           width=width,tail_valid=int(valid[:,BUDGET:].sum().item()),
           bit_exact=True,elapsed_ms=round((time.monotonic()-t0)*1000,3))
