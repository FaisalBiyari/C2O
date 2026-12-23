"""Stage 7B eager-only host-authoritative QSA; scheduler IDs are retained.
Verify mode compares every query against the normal GPU-resident operator.
Host mode redirects fused preparation to bounded staging and never reads
historical GPU KV after arming. Stage 7B uses meta-only source descriptors.
"""
import ctypes as ct
import os
import torch
from . import stage8_profile as _stage8p
from .stage6_shadow import (State, STATES, WORK, C, M, K, HOT, HOT_PAGE,
                            D, P, require, check, ptr, stream, record)

RUN_MODE=os.environ.get('RUN_MODE','verify')
MAX_BATCH=int(os.environ['PREFILL_BATCH'])
assert MAX_BATCH in (8192,16384,32768,65536)
MAX_ROWS=2162688 # 2112 MiB; >16*ceil(131072/400)*400 rows
PF_CAP=32768 # 64 MiB payload + 0.75 MiB metadata per QSA layer
PF_CACHE_BYTES=PF_CAP*(1024+3*4)
assert PF_CAP & (PF_CAP-1)==0
_SELECT_STREAM=None
PREFILL_CACHE_POLICY='uncached'

def active():
    return RUN_MODE in ('verify','host') and (WORK/'ARMED').is_file() and WORK.name!='page-preflight'

def state_for(layer, merged):
    require(merged.ndim==4 and merged.shape[2:]==(1,2*D),f'KV shape {merged.shape}')
    require(merged.dtype==torch.bfloat16 and merged.stride(-1)==1 and merged.shape[1]==400,'source cache contract')
    require(merged.stride(0)%2==0 and merged.stride(1)%2==0 and merged.stride(1)>=2*D and merged.stride(0)>=merged.shape[1]*merged.stride(1),'source stride contract')
    require(not torch.cuda.is_current_stream_capturing(),'eager only')
    name=str(layer.layer_name)
    if name not in STATES:
        require(len(STATES)<13,'too many QSA owners')
        s=State(merged,name)
        s.lib.stage7_gather.argtypes=[P,P,ct.c_int,P,P,P]
        s.lib.stage7_gather.restype=ct.c_int
        s.lib.stage7_publish.argtypes=[P,P,P,ct.c_int,P,P]
        s.lib.stage7_publish.restype=ct.c_int
        s.lib.stage7b_reset.argtypes=[P,P,ct.c_int,ct.c_int,P,P]
        s.lib.stage7b_reset.restype=ct.c_int
        s.lib.stage8p3_gather.argtypes=[P,P,ct.c_int,P,P,P,P,P,P,P,P]
        s.lib.stage8p3_gather.restype=ct.c_int
        s.lib.stage8p3_invalidate.argtypes=[P,P,ct.c_int,ct.c_int,P,P]
        s.lib.stage8p3_invalidate.restype=ct.c_int
        s.lib.stage8p4_compact.argtypes=[P]*4+[ct.c_int]*4+[ct.c_uint64]*5+[P]*6+[ct.c_int,P]
        s.lib.stage8p4_compact.restype=ct.c_int
        s.lib.stage8p5_checked_publish.argtypes=[P,P,P,P,ct.c_int,P,P,P]
        s.lib.stage8p5_checked_publish.restype=ct.c_int
        s.pf_cache=None
        s.pending=None
        s.overlap=None
        # Same page size as the original fused writer; contiguous rows.
        if RUN_MODE=='host':
            s.staging=torch.empty(((MAX_BATCH+399)//400,400,1,2*D),device=s.device,dtype=merged.dtype)
        STATES[name]=s
    s=STATES[name]
    require(s.cache_ptr==merged.data_ptr() and s.cache_stride==merged.stride() and (s.pages,s.page)==merged.shape[:2],'source storage changed')
    return s

def reset_blocks(block_ids):
    if not STATES or not block_ids: return
    # Same global block-ID namespace; only clear pages the scheduler has freed
    # and reassigned. Invalidate slot ownership before resetting versions.
    values=sorted(set(int(x) for x in block_ids))
    for s in STATES.values():
        require(s.pending is None and s.overlap is None and min(values)>=0 and max(values)<s.pages,'reset bounds or pending transaction')
        pages=torch.tensor(values,device=s.device,dtype=torch.int32)
        # Clear exact physical-row ownership before native versions are reset.
        # This prevents an ABA hit when a reassigned row returns to version 1.
        if s.pf_cache is not None:
            check(s.lib.stage8p3_invalidate(s.handle,ptr(pages),len(values),s.page,ptr(s.pf_tags),stream(s.device)),'prefill page invalidation')
        check(s.lib.stage7b_reset(s.handle,ptr(pages),len(values),s.page,ptr(s.write_error),stream(s.device)),'reset pages')
        require(s.write_error.item()==0,'reset error')


def prepare_target(layer, slots):
    with _stage8p.span('host_prepare_target'):
        merged=layer.kv_cache.transpose(1,2)
        if not active():
            require(merged.device.type!='meta','metadata-only cache cannot enter fused GPU fallback')
            return merged,slots
        s=state_for(layer,merged)
        require(s.pending is None and s.overlap is None,'unconsumed fused transaction')
        require(slots.ndim==1 and slots.dtype in (torch.int32,torch.int64) and 0<slots.numel()<=MAX_BATCH,'slot shape')
        require(slots.device==s.device,'slot device')
        if RUN_MODE=='verify':
            # Preserve the preexisting GPU-resident oracle branch exactly.
            require(not ((slots < -1)|(slots>=s.rows)).any().item(),'slot bounds')
            physical=slots.to(torch.int32).contiguous()
            valid=physical[physical>=0]
            require(torch.unique(valid).numel()==valid.numel(),'duplicate physical writes')
            s.pending=physical
            return merged,slots
        # An independent 64-bit snapshot avoids aliasing and truncation, including
        # values outside int32. The fused writer uses only bounded staging slots.
        # All content checks move to checked_publish, before any historical write.
        s.pending=slots.to(dtype=torch.int64,copy=True).contiguous()
        dense=torch.arange(slots.numel(),dtype=slots.dtype,device=slots.device)
        return s.staging,torch.where(slots>=0,dense,-1)

def publish(s,merged,slots):
    with _stage8p.span('host_publish'):
        require(s.pending is not None,'missing pending fused write')
        physical=s.pending
        if RUN_MODE=='host':
            require(slots.shape==physical.shape and slots.dtype in (torch.int32,torch.int64) and slots.device==s.device,'publish metadata contract')
            actual=slots.to(dtype=torch.int64).contiguous()
            seen=torch.empty((4*MAX_BATCH,),device=s.device,dtype=torch.int32)
            check(s.lib.stage8p5_checked_publish(s.handle,ptr(s.staging),ptr(physical),ptr(actual),physical.numel(),ptr(seen),ptr(s.write_error),stream(s.device)),'checked staged publish launch')
            error=int(s.write_error.item())
            require(error==0,f'checked staged publish rejected: status={error}')
            # Extra same-step payload check only during the explicitly unmeasured
            # live warmup. Never consume an unchecked native publication.
            if (WORK/'PREFILL_VERIFY_ARMED').is_file():
                mask=physical>=0
                rows=physical[mask].to(torch.int32).contiguous()
                if rows.numel():
                    oracle=torch.empty((rows.numel(),2*D),device=s.device,dtype=torch.bfloat16)
                    check(s.lib.stage7_gather(s.handle,ptr(rows),rows.numel(),ptr(oracle),ptr(s.write_error),stream(s.device)),'live publication gather')
                    require(s.write_error.item()==0,'live publication gather error')
                    expected=s.staging.view(-1,2*D)[:physical.numel()][mask]
                    require(torch.equal(oracle.view(torch.int16),expected.contiguous().view(torch.int16)),f'live checked publication payload mismatch {s.name}')
                    record(s.rank,'stage8p5_publish_oracle',layer=s.name,rows=rows.numel(),profile_wave=bool((WORK/'PROFILE_ARMED').is_file()))
        else:
            require(torch.equal(physical,slots.to(torch.int32)),'fused write metadata changed')
            writes=physical[physical>=0].contiguous()
            check(s.lib.stage6_mirror(s.handle,ptr(merged),ptr(writes) if writes.numel() else ptr(s.counts),writes.numel(),s.page,merged.stride(0)//2,merged.stride(1)//2,ptr(s.write_error),stream(s.device)),'oracle mirror')
            require(s.write_error.item()==0,'write error')
        s.pending=None

def first_score_chunk(indexer,q,metadata):
    from .qsa import qsa_mqa_paged,_LOGITS_WORKSPACE_BYTES
    cache=indexer.compressed_key_cache.kv_cache
    columns=metadata.block_table.shape[1]*cache.shape[1]
    require(columns>0 and indexer.token_topk==2048 and indexer.compress_ratio==4,'score geometry')
    n=min(q.shape[0],max(1,_LOGITS_WORKSPACE_BYTES//max(columns*4,1)))
    require(n>0 and n*columns*4<=_LOGITS_WORKSPACE_BYTES,'score workspace exceeds bound')
    return qsa_mqa_paged(q[:n],cache,metadata.block_table,metadata.token_to_req[:n],metadata.logical_positions[:n],metadata.seq_lens,indexer.compress_ratio)


def check_selection(scores,selected,metadata):
    """Validate actual ordered expansion and top-k membership, not just sets.

    This is a diagnostic oracle. Preserve the native selector's output order
    in inference. Different legal tie choices/order are recorded, not silently
    treated as proof of bit-exact model output.
    """
    logits,visible=scores;n,columns=logits.shape
    require(columns>0 and visible.shape==(n,) and selected.shape[0]>=n and selected.shape[1]==2051,'selection oracle shape')
    pos=metadata.logical_positions[:n].long();req=metadata.token_to_req[:n].long();lengths=metadata.seq_lens[req].long()
    vis=torch.minimum((pos+1)//4,lengths//4)
    require(torch.equal(visible.long(),vis) and bool(((vis>=0)&(vis<=columns)).all().item()),'visible block mismatch')
    count=vis.clamp(max=512)
    chosen=selected[:n,:2048].reshape(n,512,4)[:,:,0].long()//4
    used=torch.arange(512,device=selected.device)[None,:]<count[:,None]
    require(bool((~used|((chosen>=0)&(chosen<vis[:,None]))).all().item()),'top-k bounds')
    ordered=torch.sort(torch.where(used,chosen,columns),dim=1).values
    require(not bool(((ordered[:,1:]==ordered[:,:-1])&(ordered[:,1:]<columns)).any().item()),'duplicate selected blocks')
    safe=chosen.clamp(min=0,max=columns-1)
    picked=logits.gather(1,safe)
    kth=torch.topk(logits,min(512,columns),dim=1,sorted=True).values[:,-1:]
    require(bool((~used|(torch.isfinite(picked)&((count[:,None]<512)|(picked>=kth)))).all().item()),'selected score below top-k cutoff')
    col=torch.arange(2051,device=selected.device)[None,:]
    expanded=count[:,None]*4;tail_start=((pos+1)//4)[:,None]*4
    tok=torch.where(col<expanded,chosen[:,(col[0]//4).clamp(max=511)]*4+col%4,tail_start+col-expanded)
    valid=((col<expanded)|((col>=expanded)&(col-expanded<(pos+1)[:,None]-tail_start)&(col-expanded<3)))&(tok>=0)&(tok<lengths[:,None])
    expect=torch.where(valid,tok,-1).to(torch.int32)
    require(torch.equal(expect,selected[:n]),'causal expansion mismatch')


def select_overlapped(layer,indexer,q,metadata,out):
    """Overlap only independent score generation, never native top-k."""
    global _SELECT_STREAM
    if not active() or RUN_MODE!='host' or q.shape[0]<=12:
        return indexer._select(q,metadata,out)
    s=STATES.get(str(layer.layer_name))
    require(s is not None and s.pending is not None and s.overlap is None,'selection without unique pending write')
    require(not torch.cuda.is_current_stream_capturing(),'overlap requires eager execution')
    require(out is not None and out.shape==(q.shape[0],K) and out.dtype==torch.int32 and out.is_contiguous(),'overlap output geometry')
    require(out.data_ptr()==layer.topk_indices_buffer.data_ptr(),'selection output not owned by current layer')
    cache=indexer.compressed_key_cache.kv_cache
    inputs=(q,cache,metadata.block_table,metadata.token_to_req,metadata.logical_positions,metadata.seq_lens)
    require(all(t.device==s.device for t in (*inputs,out)),'overlap device mismatch')
    stor=lambda t:t.untyped_storage().data_ptr()
    require(stor(s.staging)!=stor(out) and all(stor(t) not in (stor(s.staging),stor(out)) for t in inputs),'overlap alias')
    caller=torch.cuda.current_stream(s.device)
    if _SELECT_STREAM is None:_SELECT_STREAM=torch.cuda.Stream(device=s.device)
    side=_SELECT_STREAM
    require(side.device==s.device and side.cuda_stream!=caller.cuda_stream,'independent score stream required')
    sampled=_stage8p.CURRENT is not None
    anchor=torch.cuda.Event(enable_timing=True) if sampled else None
    begin=torch.cuda.Event(enable_timing=True) if sampled else None
    done=torch.cuda.Event(enable_timing=sampled)
    if sampled:anchor.record(caller)
    side.wait_stream(caller)
    try:
        for t in inputs:t.record_stream(side)
        with torch.cuda.stream(side):
            if sampled:begin.record(side)
            scores=first_score_chunk(indexer,q,metadata)
            done.record(side)
    except BaseException:
        side.synchronize()
        raise
    s.overlap=dict(caller=caller,side=side,done=done,anchor=anchor,begin=begin,
                   indexer=indexer,q=q,metadata=metadata,out=out,inputs=inputs,scores=scores)
    # Only shape/identity may be inspected before publish_with_selection.
    # No top-k output is written or read on the score stream.
    return out


def publish_with_selection(s,merged,slots,selected):
    ticket=s.overlap
    if ticket is None:
        publish(s,merged,slots)
        return False
    caller=torch.cuda.current_stream(s.device)
    sampled=ticket['anchor'] is not None
    pub_start=torch.cuda.Event(enable_timing=True) if sampled else None
    pub_end=torch.cuda.Event(enable_timing=True) if sampled else None
    try:
        require(caller.cuda_stream==ticket['caller'].cuda_stream,'publication stream changed')
        require(selected.data_ptr()==ticket['out'].data_ptr() and selected.shape==ticket['out'].shape,'selection owner changed before publication')
        if sampled:pub_start.record(caller)
        publish(s,merged,slots)
        if sampled:pub_end.record(caller)
    finally:
        # Even rejected writes must join outstanding score reads. No top-k
        # or attention runs after a failed publication.
        try:caller.wait_event(ticket['done'])
        finally:s.overlap=None
    if sampled:
        _stage8p.details(overlap_events=(ticket['anchor'],ticket['begin'],ticket['done'],pub_start,pub_end),overlapped_score_rows=int(ticket['scores'][0].shape[0]))
    scores=ticket['scores']
    for t in scores:t.record_stream(caller)
    verify=WORK.name=='stage8a-preflight' or (WORK/'PREFILL_VERIFY_ARMED').is_file()
    if verify:
        ref=first_score_chunk(ticket['indexer'],ticket['q'],ticket['metadata'])
        require(torch.equal(scores[0].view(torch.int32),ref[0].view(torch.int32)) and torch.equal(scores[1],ref[1]),f'overlapped score oracle mismatch {s.name}')
    got=ticket['indexer']._select(ticket['q'],ticket['metadata'],selected,first_scores=scores)
    require(got.data_ptr()==selected.data_ptr() and got.shape==selected.shape,'selection changed owned output')
    if verify:
        check_selection(scores,selected,ticket['metadata'])
        record(s.rank,'stage8p7_select_oracle',layer=s.name,rows=len(selected),score_rows=int(scores[0].shape[0]),score_bit_exact=True,membership_valid=True,profile_wave=bool((WORK/'PROFILE_ARMED').is_file()))
    return True


def validate_index_meta(s,selected,table,req):
    require(selected.ndim==2 and selected.shape[1]==K and 0<len(selected)<=MAX_BATCH,'selection shape')
    require(req.shape==(len(selected),) and table.ndim==2 and table.shape[0]>0 and table.shape[1]>0,'metadata shape')
    require(selected.dtype==table.dtype==req.dtype==torch.int32,'metadata dtype')
    require(selected.device==table.device==req.device==s.device,'metadata device')
    require(all(x>=0 for a in (selected,table,req) for x in a.stride()),'metadata stride')

def physical_ids(s,selected,table,req):
    with _stage8p.span('host_physical_ids'):
        validate_index_meta(s,selected,table,req)
        require(not ((req<0)|(req>=C)|(req>=table.shape[0])).any().item(),'request index')
        require(not (selected < -1).any().item(),'negative selection other than sentinel')
        safe=selected.clamp_min(0).long(); page=safe//s.page
        phys=table[req.long()[:,None],page.clamp_max(table.shape[1]-1)]
        valid=(selected>=0)&(page<table.shape[1])&(phys>=0)&(phys<s.pages)
        require(not ((selected>=0)&~valid).any().item(),'nonnegative selection maps to invalid page')
        return torch.where(valid,phys.long()*s.page+safe%s.page,-1).to(torch.int32),valid

def native_compact(s,selected,table,req,limit=MAX_ROWS):
    validate_index_meta(s,selected,table,req)
    require(s.page==400 and 0<s.rows<=17039360 and 0<limit<=MAX_ROWS,'native compaction capacity')
    # All temporary storage is stream-ordered PyTorch storage, not a new
    # permanent allocation per layer. Additional index workspace grows with MAX_BATCH, including 4*N*2051 bytes for remap.
    opts=dict(device=s.device,dtype=torch.int32)
    tiles=(s.rows+255)//256
    marks=torch.empty((s.rows,),**opts)
    counts=torch.empty((tiles,),**opts);offsets=torch.empty_like(counts)
    rows=torch.empty((limit,),**opts);remap=torch.empty(selected.shape,**opts)
    status=torch.empty((2,),**opts)
    check(s.lib.stage8p4_compact(s.handle,ptr(selected),ptr(table),ptr(req),len(selected),table.shape[0],table.shape[1],s.page,*selected.stride(),*table.stride(),req.stride(0),ptr(marks),ptr(counts),ptr(offsets),ptr(rows),ptr(remap),ptr(status),limit,stream(s.device)),'native compaction launch')
    error,count=status.tolist()
    require(error==0 and 0<=count<=limit,'native compaction validation: status=%d count=%d limit=%d'%(error,count,limit))
    rows=rows[:count]
    # Check sorted row IDs and every inverse-map entry, including duplicates
    # and sentinel padding, independently of the native implementation.
    if WORK.name in ('stage7-preflight','stage8a-preflight') or (WORK/'PREFILL_VERIFY_ARMED').is_file():
        # Independent reference built in <=2048-query chunks. The full native
        # output still uses the original batch size; every inverse entry is checked.
        seen=torch.zeros(s.rows,device=s.device,dtype=torch.bool)
        for lo in range(0,len(selected),2048):
            physical,valid=physical_ids(s,selected[lo:lo+2048],table,req[lo:lo+2048])
            ref_part=torch.unique(physical[valid],sorted=True).long()
            seen.index_fill_(0,ref_part,True)
            del physical,valid,ref_part
        ref=torch.nonzero(seen,as_tuple=False).flatten().to(torch.int32)
        require(torch.equal(rows,ref),f'native compaction sorted union mismatch {s.name}')
        lut=torch.full((s.rows,),-1,device=s.device,dtype=torch.int32)
        lut[ref.long()]=torch.arange(len(ref),device=s.device,dtype=torch.int32)
        for lo in range(0,len(selected),2048):
            physical,valid=physical_ids(s,selected[lo:lo+2048],table,req[lo:lo+2048])
            expect=torch.where(valid,lut[physical.clamp_min(0).long()],-1)
            require(torch.equal(remap[lo:lo+2048],expect),f'native compaction inverse mismatch {s.name} chunk {lo}')
            del physical,valid,expect
        del seen,ref,lut
        record(s.rank,'stage8p4_compact_oracle',layer=s.name,rows=len(selected),unique=count,profile_wave=bool((WORK/'PROFILE_ARMED').is_file()))
    return rows,remap

def prefill_gather(s,rows,scratch,policy=None):
    count=rows.numel()
    require(0<count<=MAX_ROWS and rows.dtype==torch.int32 and rows.ndim==1,'prefill row contract')
    require(rows.device==scratch.device==s.device and scratch.dtype==torch.bfloat16 and scratch.is_contiguous() and scratch.shape[1:]==(2*D,) and scratch.shape[0]>=count,'prefill scratch contract')
    if policy is None:policy=PREFILL_CACHE_POLICY
    require(policy in ('uncached','adaptive'),'prefill cache policy')
    a=SCRATCH_AUDIT.setdefault(s.name,dict(calls=0,partitioned_calls=0,max_partitions=0,max_union=0,max_scratch_rows=0,max_allocated_scratch_rows=0,rows=0,misses=0,uncached_gathers=0,cached_gathers=0))
    # Only allocate the optional row cache with sufficient driver headroom.
    # The native direct gather enforces the same physical bounds and nonzero
    # row versions, writing the SAME sorted union into the SAME scratch.
    # No cache allocation or retry of an already-launched kernel is necessary.
    if policy=='adaptive' and s.pf_cache is None and not getattr(s,'pf_bypassed',False):
        free,_=torch.cuda.mem_get_info(s.device)
        if free>=4*2**30+PF_CACHE_BYTES+256*2**20 and not getattr(s,'pf_bypassed',False):
            cache=tags=versions=winners=None
            try:
                cache=torch.empty((PF_CAP,2*D),device=s.device,dtype=torch.bfloat16)
                tags=torch.full((PF_CAP,),-1,device=s.device,dtype=torch.int32)
                versions=torch.zeros_like(tags)
                winners=torch.empty_like(tags)
            except torch.OutOfMemoryError:
                # Keep State untouched; no native kernel was launched. Do
                # not retry an actual kernel error or partial publication.
                cache=tags=versions=winners=None
                s.pf_bypassed=True
                record(s.rank,'stage121_cache_allocation_oom',layer=s.name,free_hbm_bytes=int(free))
            else:
                s.pf_cache,s.pf_tags,s.pf_versions,s.pf_winners=cache,tags,versions,winners
                record(s.rank,'stage8p3_cache',layer=s.name,cache_rows=PF_CAP,cache_bytes=PF_CACHE_BYTES)
        elif not getattr(s,'pf_bypassed',False):
            s.pf_bypassed=True
            record(s.rank,'stage121_cache_bypass',layer=s.name,free_hbm_bytes=int(free),required_bytes=4*2**30+PF_CACHE_BYTES+256*2**20)
    rows=rows.contiguous()
    if policy=='uncached' or s.pf_cache is None:
        check(s.lib.stage7_gather(s.handle,ptr(rows),count,ptr(scratch),ptr(s.write_error),stream(s.device)),'direct prefill gather')
        require(s.write_error.item()==0,'uninitialized or invalid full prefill row')
        miss=count
        a['uncached_gathers']+=1
        if a['uncached_gathers']==1:
            free,_=torch.cuda.mem_get_info(s.device)
            record(s.rank,'stage121_uncached_first',layer=s.name,rows=count,scratch_rows=scratch.shape[0],free_hbm_bytes=int(free),allocated_bytes=int(torch.cuda.memory_allocated(s.device)),reserved_bytes=int(torch.cuda.memory_reserved(s.device)))
        # A repeated invocation of the same direct kernel is not an
        # independent oracle. Native fixture checks deterministic payload
        # and cached/direct equality; live publication + compaction oracles
        # and attention numerical checks are unchanged.
        return int(miss)
    flags=torch.empty((count,),device=s.device,dtype=torch.int32)
    check(s.lib.stage8p3_gather(s.handle,ptr(rows),count,ptr(scratch),ptr(s.pf_cache),ptr(s.pf_tags),ptr(s.pf_versions),ptr(s.pf_winners),ptr(flags),ptr(s.write_error),stream(s.device)),'cached prefill gather')
    error,miss=torch.stack((s.write_error[0],flags.sum(dtype=torch.int32))).tolist()
    require(error==0,'uninitialized or invalid full prefill row')
    require(0<=miss<=count,'prefill miss count')
    a['cached_gathers']+=1
    if (WORK/'PREFILL_VERIFY_ARMED').is_file():
        for lo in range(0,count,65536):
            hi=min(count,lo+65536)
            part=rows[lo:hi].contiguous()
            oracle=torch.empty_like(scratch[lo:hi])
            check(s.lib.stage7_gather(s.handle,ptr(part),hi-lo,ptr(oracle),ptr(s.write_error),stream(s.device)),'uncached same-step gather')
            require(s.write_error.item()==0,'uncached same-step gather error')
            require(torch.equal(scratch[lo:hi].view(torch.int16),oracle.view(torch.int16)),f'live prefill payload mismatch {s.name} chunk {lo}')
            del oracle,part
    return int(miss)


# Stage9B-SCRATCH: independent query rows can be evaluated in request groups.
# Preserve the original batch's QSA reduction profile; never split one query's
# ordered K=2051 selection or modify the scheduler's physical block table.
PREFILL_GROUP_SLOTS=1
SCRATCH_AUDIT={}

def bounded_prefill(s,query,selected,table,req,req_list,group_slots=PREFILL_GROUP_SLOTS):
    from .qsa import qsa_sparse_paged_attention
    validate_index_meta(s,selected,table,req)
    require(C==32 and group_slots in (1,2) and query.shape==(len(selected),3,D)
            and query.dtype==torch.bfloat16 and query.device==s.device,
            '9B bounded prefill geometry')
    require(len(req_list)==len(req) and all(0<=r<C and r<table.shape[0] for r in req_list),
            '9B bounded prefill request index')
    limit=540672*group_slots
    require(MAX_ROWS==2162688 and limit<=MAX_ROWS,'11B qualified scratch cap')
    require(s.page==400 and limit%HOT_PAGE==0 and group_slots*table.shape[1]*s.page<=limit,
            '9B bounded prefill table width exceeds group capacity')
    groups=[[] for _ in range((C+group_slots-1)//group_slots)]
    for i,r in enumerate(req_list): groups[r//group_slots].append(i)
    # Sparse admission: if even the conservative full-table bound fits,
    # preserve the original full query shape and avoid redundant gathers.
    if len(set(req_list))*table.shape[1]*s.page<=limit:
        groups=[list(range(len(req_list)))]
    groups=[g for g in groups if g]
    require(sum(map(len,groups))==len(req_list),'9B partition coverage')
    output=torch.empty_like(query) if len(groups)>1 else None
    total=misses=peak=peak_alloc=0
    for indices in groups:
        whole=len(indices)==len(req_list)
        if whole:
            q,sel,r=query,selected,req
            idx=None
        else:
            idx=torch.tensor(indices,device=s.device,dtype=torch.long)
            q=query.index_select(0,idx);sel=selected.index_select(0,idx);r=req.index_select(0,idx)
        with _stage8p.span('host_prefill_compact'):
            rows,remap=native_compact(s,sel,table,r,limit=limit)
        count=rows.numel()
        require(count<=limit,'9B bounded union exceeds scratch')
        # Same grouping, selection order, native remap and reduction
        # profile. Allocate only the union, rounded to 1 MiB (1024 rows).
        allocated=max(HOT_PAGE,((count+1023)//1024)*1024)
        require(count<=allocated<=limit and allocated%HOT_PAGE==0,'stage121 dynamic scratch bounds')
        with _stage8p.span('host_prefill_alloc'):
            scratch=torch.empty((allocated,2*D),device=s.device,dtype=torch.bfloat16)
        pages=scratch.view(-1,HOT_PAGE,1,2*D);k,v=pages.split(D,dim=-1)
        tab=torch.arange(pages.shape[0],device=s.device,dtype=torch.int32).repeat(C,1)
        require(tab.shape==(C,allocated//HOT_PAGE),'stage121 dynamic table geometry')
        peak_alloc=max(peak_alloc,allocated)
        with _stage8p.span('host_prefill_gather'):
            miss=prefill_gather(s,rows,scratch) if count else 0
        with _stage8p.span('host_sparse_attention'):
            part=qsa_sparse_paged_attention(q,k,v,remap,tab,r,
                                           _profile_query_rows=len(query))
            if whole:output=part
            else:output.index_copy_(0,idx,part)
        total+=count;misses+=miss;peak=max(peak,count)
        # Same-stream ordering protects scratch from the previous attention
        # read before subsequent gather writes. Do not retain per-group tensors.
        del q,sel,r,idx,rows,remap,part,tab,k,v,pages,scratch
    require(output is not None and 0<=misses<=total,'9B partition result')
    _stage8p.details(prefill_scratch_rows=peak_alloc,prefill_table_width=peak_alloc//HOT_PAGE,
                     prefill_partitions=len(groups),prefill_peak_union=peak,
                     prefill_unique_scope='partition_sum',prefill_group_slots=group_slots)
    # Host-authoritative path only; count completed calls with no extra GPU synchronization.
    a=SCRATCH_AUDIT.setdefault(s.name,dict(calls=0,partitioned_calls=0,max_partitions=0,max_union=0,max_scratch_rows=0,max_allocated_scratch_rows=0,rows=0,misses=0,uncached_gathers=0,cached_gathers=0))
    a['calls']+=1; a['partitioned_calls']+=int(len(groups)>1)
    a['max_partitions']=max(a['max_partitions'],len(groups))
    a['max_union']=max(a['max_union'],peak)
    a['max_scratch_rows']=max(a['max_scratch_rows'],limit)
    a['max_allocated_scratch_rows']=max(a['max_allocated_scratch_rows'],peak_alloc)
    a['rows']+=total; a['misses']+=misses
    return output,total,misses,dict(partitions=len(groups),peak_union=peak,
                                    scratch_rows=peak_alloc,scratch_cap=limit,group_slots=group_slots)

def attend(s,query,selected,table,req):
    from .qsa import qsa_sparse_paged_attention
    validate_index_meta(s,selected,table,req)
    req_list=req.tolist()
    require(all(0<=r<C and r<table.shape[0] for r in req_list),'request index')
    per_req=[[] for _ in range(C)]
    for i,r in enumerate(req_list): per_req[r].append(i)
    maxq=max(map(len,per_req))
    if maxq<=M:
        with _stage8p.span('host_hot_residency'):
            physical,valid=physical_ids(s,selected,table,req)
            # Preserve original query ordering and full query count, including MTP.
            offsets=[0]*C; qi=[]
            for r in req_list: qi.append(offsets[r]);offsets[r]+=1
            rq=req.long(); qid=torch.tensor(qi,device=s.device,dtype=torch.long)
            s.ids.fill_(-1);s.ids[rq,qid]=physical
            check(s.lib.stage6_run(s.handle,ptr(s.ids),ptr(s.slots),ptr(s.counts),ptr(s.errors),ptr(s.hot),stream(s.device)),'residency')
            require(not s.errors.any().item(),'residency error')
            remap=s.slots[rq,qid].contiguous()
            require(torch.equal(remap>=0,valid) and not ((remap<-1)|(remap>=HOT)).any().item(),'hot remap')
            unique=sum(int(torch.unique(s.ids[r][s.ids[r]>=0]).numel()) for r in range(C))
            miss=int(s.counts.sum().item()); require(0<=miss<=unique,'miss count')
        with _stage8p.span('host_sparse_attention'):
            result=qsa_sparse_paged_attention(query,s.hot_k,s.hot_v,remap,s.hot_table,req)
        return result,'hot',unique,miss,maxq
    # Bounded request-partitioned gather; original per-query reduction profile.
    result,unique,miss,stats=bounded_prefill(s,query,selected,table,req,req_list)
    return result,'prefill',unique,miss,maxq

@torch.inference_mode()
def run_attention(layer,query,merged,key,value,selected,table,req,slots,output):
    from .qsa import qsa_sparse_paged_attention
    s=state_for(layer,merged)
    require(query.shape==(len(selected),3,D) and query.dtype==torch.bfloat16,'query contract')
    overlapped=publish_with_selection(s,merged,slots.flatten()[:len(query)],selected)
    _stage8p.details(overlapped_selection=overlapped)
    result,path,unique,miss,maxq=attend(s,query,selected,table,req)
    _stage8p.details(path=path, unique=int(unique), misses=int(miss), max_queries=int(maxq))
    with _stage8p.span('host_validate_copy'):
        require(torch.isfinite(result).all().item(),'nonfinite attention')
        if RUN_MODE=='verify':
            original=qsa_sparse_paged_attention(query,key,value,selected,table,req)
            require(torch.equal(original.contiguous().view(torch.int16),result.contiguous().view(torch.int16)),f'full batch mismatch {s.name} {path} rows={len(query)}')
        output.copy_(result)
    s.steps+=1
    record(s.rank,'stage7_step',layer=s.name,rows=len(query),path=path,unique=unique,misses=miss,max_queries=maxq,mode=RUN_MODE,oracle_checked=RUN_MODE=='verify',prefill_oracle_checked=bool(path=='prefill' and unique and PREFILL_CACHE_POLICY=='adaptive' and s.pf_cache is not None and (WORK/'PREFILL_VERIFY_ARMED').is_file()),profile_wave=bool((WORK/'PROFILE_ARMED').is_file()),selection_overlap=overlapped)

@torch.inference_mode()
def cleanup_worker(worker):
    rank=torch.cuda.current_device(); closed=0; errors=0
    for state in list(STATES.values()):
        require(state.pending is None and state.overlap is None,'pending transaction on shutdown')
        rc=state.close(); closed+=1;errors+=bool(rc)
    STATES.clear()
    torch.cuda.synchronize()
    return dict(rank=rank,closed=closed,errors=errors)

