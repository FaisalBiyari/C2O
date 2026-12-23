"""Stage 8PC2-B2: group-aware worker copy transaction; eager synchronous pilot."""
import ctypes as ct
import json
import os
from vllm.v1.core.stage7c_pool import COUNTS, EXPECTED, require
from .stage8pc2_cow import plan_copies, gpu_blocks, copy_gpu_blocks, copy_host_page


def empty_stats():
    return dict(steps=0, pairs_by_group=[0]*6, gpu_checks=0, host_checks=0,
                host_rows_checked=0)


def bind_worker(runner, caches):
    groups=runner.kv_cache_config.kv_cache_groups
    require(len(groups)==6,'copy arena groups')
    require(set(caches)=={n for g in groups for n in g.layer_names},'copy arena membership')
    require({n for n,t in caches.items() if t.device.type=='meta'}==EXPECTED,'copy host ownership')
    arenas={g:gpu_blocks([caches[n] for n in group.layer_names],g) for g,group in enumerate(groups)}
    require(len({t.untyped_storage().data_ptr() for t in arenas.values()})==6,'copy arena alias')
    runner._pc2_arenas=arenas
    runner._pc2_stats=empty_stats()


def versions(s,pg):
    import torch
    from .stage7_host import ptr,stream,check
    fn=s.lib.stage8pc2_read_versions
    fn.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p];fn.restype=ct.c_int
    out=torch.empty(s.page,device=s.device,dtype=torch.int32)
    check(fn(s.handle,pg,s.page,ptr(out),stream(s.device)),'PC2 version read')
    return out


def read_rows(s,pg,offsets):
    import torch
    from .stage7_host import ptr,stream,check
    ids=(offsets+pg*s.page).to(torch.int32).contiguous()
    data=torch.empty((len(ids),512),device=s.device,dtype=torch.bfloat16)
    check(s.lib.stage7_gather(s.handle,ptr(ids),len(ids),ptr(data),ptr(s.write_error),stream(s.device)),'PC2 copy readback')
    require(s.write_error.item()==0,'PC2 initialized copy rows unreadable')
    return data.view(torch.int16)


def checked_host_copy(s,a,b):
    import torch
    va=versions(s,a);vb=versions(s,b)
    require(bool(va[0].ne(0).item()) and not bool(vb.ne(0).any().item()),'PC2 source invalid or destination not reset')
    valid=torch.nonzero(va.ne(0),as_tuple=False).flatten()
    original=read_rows(s,a,valid)
    copy_host_page(s,a,b)
    require(torch.equal(versions(s,a),va),'PC2 source versions changed')
    require(torch.equal(versions(s,b),va.ne(0).to(torch.int32)),'PC2 copied version mask mismatch')
    require(torch.equal(read_rows(s,b,valid),original) and torch.equal(read_rows(s,a,valid),original),'PC2 host byte mismatch')
    return len(valid)


def apply_cache_step(runner,output):
    """Called by actual V2 update_requests before applying block tables/forward.
    Copy and reset IDs remain global until dispatch. Validate before zeroing.
    """
    import torch
    from . import stage7_host as host
    copies=output.kv_cache_block_copies or ()
    zeros=output.new_block_ids_to_zero or ()
    if not copies:
        if zeros:
            require(runner.kv_block_zeroer is not None,'PC2 zeroer missing')
            runner.kv_block_zeroer.zero_block_ids(zeros)
        return
    require(os.environ.get('STAGE8PC2_MODE') in ('fixture','pilot'),'PC2 copy mode not armed')
    require(output.total_num_scheduled_tokens>0 and not torch.cuda.is_current_stream_capturing(),'PC2 copy outside eager nonempty step')
    plans=plan_copies(copies,zeros)
    arenas=runner._pc2_arenas
    require(set(arenas)==set(range(6)),'PC2 missing arenas')
    for g,ps in plans.items():
        require(len(arenas[g])==COUNTS[g]+1 and all(0<a<len(arenas[g]) and 0<b<len(arenas[g]) for a,b in ps),'PC2 physical endpoint bounds')
    states=host.STATES
    if 5 in plans:
        require(host.active(),'PC2 host path not armed')
        names=EXPECTED if os.environ['STAGE8PC2_MODE']=='pilot' else {'pc2_fixture'}
        require(set(states)==names,'PC2 incomplete host owners')
        require(all(s.pending is None and s.overlap is None and all(0<a<s.pages and 0<b<s.pages for a,b in plans[5]) for s in states.values()),'PC2 host geometry/pending write')
    # Host reset also invalidates the prefill and hot caches. GPU reset only
    # touches each owning arena. Neither source nor null page may be cleared.
    if zeros:
        require(runner.kv_block_zeroer is not None,'PC2 zeroer missing')
        runner.kv_block_zeroer.zero_block_ids(zeros)
    stats=runner._pc2_stats
    for g,ps in plans.items():
        for a,b in ps:
            arena=arenas[g];original=arena[a].clone()
            copy_gpu_blocks(arena,[(a,b)])
            require(torch.equal(arena[a],original) and torch.equal(arena[b],original),'PC2 GPU byte mismatch')
            stats['gpu_checks']+=1
            if g==5:
                for s in states.values():
                    stats['host_rows_checked']+=checked_host_copy(s,a,b)
                    stats['host_checks']+=1
            stats['pairs_by_group'][g]+=1
    # Current-stream copies and readback are complete before forward starts.
    torch.cuda.synchronize()
    stats['steps']+=1
    print('STAGE8PC2_WORKER_COPY',json.dumps(dict(rank=torch.cuda.current_device(),pairs={g:len(ps) for g,ps in plans.items()},**stats)),flush=True)
