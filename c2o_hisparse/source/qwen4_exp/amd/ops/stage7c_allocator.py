"""Physically separate GPU cache arenas, preserving the original scheduler config."""
from dataclasses import replace
from pathlib import Path
import json,os
import torch
from vllm.v1.core.stage7c_pool import COUNTS,TOTAL,EXPECTED,validate_groups,split_zero,require
from vllm.v1.core.kv_cache_planning import _get_kv_cache_bytes_per_block,get_kv_cache_config_from_groups
from vllm.v1.worker.utils import allocate_kv_cache,KVBlockZeroer
from . import stage7b_allocator as old

# Explicit conservative pilot budget, leaving headroom for hot pools + native
# buffers, workspaces, and activations. The old scheduler plan is not allocated.
GPU_BUDGET=17913856000

def plan_arenas(config,vllm_config,kernel_sizes,forward_context):
    validate_groups(config)
    require(vllm_config.model_config.enforce_eager and vllm_config.model_config.max_model_len==524288,'Stage 8A config')
    require(vllm_config.scheduler_config.max_num_seqs==32 and not vllm_config.scheduler_config.async_scheduling,'synchronous C16 only')
    require(vllm_config.kv_transfer_config is None,'connector forbidden')
    if vllm_config.cache_config.enable_prefix_caching:
        require(os.environ.get('STAGE8PC2_MODE') in ('fixture','pilot'),'PC2 APC mode')
        c=vllm_config.cache_config
        require(c.mamba_cache_mode=='align' and c.prefix_match_unit==4 and c.prefix_cache_retention_interval==4000 and c.enable_mamba_shared_prefix_checkpoint,'PC2 APC geometry')
        require(vllm_config.scheduler_config.max_num_batched_tokens==16384 and vllm_config.scheduler_config.long_prefill_token_threshold==400,'PC2 batch geometry')
    require(vllm_config.attention_config.hisparse_config is None,'upstream HiSparse forbidden')
    require(vllm_config.parallel_config.tensor_parallel_size==8 and vllm_config.parallel_config.pipeline_parallel_size==1,'TP8 only')
    require(len(kernel_sizes)==6 and all(k==g.kv_cache_spec.block_size for k,g in zip(kernel_sizes,config.kv_cache_groups)),'kernel splitting not qualified')
    layout=vllm_config.cache_config.get_resolved_kv_cache_layout()
    require(layout.name=='BLNHC','unexpected layout')
    sources,others,detail=old.partition(config)
    require([g for g,_ in others]==list(range(6)) and all(g==5 for g,_,_ in sources),'unexpected placement')
    descriptors={}
    for gid,name,spec in sources:
        obj=forward_context[name]
        require(type(obj).__name__=='Qwen4ExpQSAAttention' and obj.use_fused_qsa_prepare and obj.impl.octave_fmt is None,'QSA owner contract')
        descriptors[name]=old.logical_cache(spec,COUNTS[gid]+1)
    from .stage8pc2_geometry import physical_per_request
    geometry=[]
    for gid,group in enumerate(config.kv_cache_groups):
        require(set(group.layer_names)<=forward_context.keys(),'missing owner')
        # At pilot settings even the full configured request bound fits within
        # each group independently, without relying on spare pages elsewhere.
        geometry.append(physical_per_request(gid,group.kv_cache_spec,vllm_config,524288))
    print('STAGE8PC2_PHYSICAL_GEOMETRY',json.dumps(geometry),flush=True)
    plans=[];total=0
    # Planner reads global override; scope it to this synchronous private call
    # and restore it even on error. Never change the actual scheduler config.
    cache_cfg=vllm_config.cache_config
    override=cache_cfg.num_gpu_blocks_override
    require(override==TOTAL,'logical override not set')
    try:
        cache_cfg.num_gpu_blocks_override=None
        for gid,group in others:
            n=COUNTS[gid]+1
            bpb=_get_kv_cache_bytes_per_block([group],layout)
            cfg=get_kv_cache_config_from_groups(vllm_config,[group],n*bpb)
            require(cfg.num_blocks==n and len({t.size for t in cfg.kv_cache_tensors})==1,'arena plan mismatch')
            size=((n*bpb+4095)//4096)*4096
            total+=size
            plans.append((gid,cfg,size))
    finally:cache_cfg.num_gpu_blocks_override=override
    require(0<total<=GPU_BUDGET,f'physical allocation exceeds budget: {total/2**30:.3f} GiB')
    return descriptors,plans,detail,total,layout

def allocate_stage7c(config,device,vllm_config,kernel_sizes,forward_context):
    rank=int(torch.cuda.current_device())
    work=Path(os.environ['C2O_HISPARSE_STAGE6_WORK'])
    (work/f'original-plan-rank-{rank}.json').write_text(json.dumps(old.describe(config,kernel_sizes),indent=2)+'\n')
    descriptors,plans,detail,total,layout=plan_arenas(config,vllm_config,kernel_sizes,forward_context)
    free,_=torch.cuda.mem_get_info(device)
    print('STAGE11C_LIVE_ARENA_GATE',json.dumps(dict(rank=rank,free_hbm_bytes=free,arena_bytes=total,required_free_bytes=total+(6<<30))),flush=True)
    require(free>=total+(6<<30),'insufficient measured free HBM for expanded arena budget and reserve')
    all_views={};backing={};arena_reports=[]
    for gid,cfg,size in plans:
        views=allocate_kv_cache(cfg,device,layout,[kernel_sizes[gid]])
        require(set(views)==set(cfg.kv_cache_groups[0].layer_names),'arena membership mismatch')
        storage={t.untyped_storage().data_ptr():t.untyped_storage().nbytes() for t in views.values()}
        require(len(storage)==1 and sum(storage.values())==size and not set(backing)&set(storage),'arena backing mismatch')
        require(all(t.device==device and t.shape[0]==COUNTS[gid]+1 for t in views.values()),'arena view geometry')
        require(not set(all_views)&set(views),'overlap in layer ownership')
        backing.update(storage);all_views.update(views)
        arena_reports.append(dict(group=gid,blocks=cfg.num_blocks,gpu_bytes=size,layers=len(views)))
        (work/f'arena-{gid}-rank-{rank}.json').write_text(json.dumps(old.describe(cfg,[kernel_sizes[gid]]),indent=2)+'\n')
    all_views.update(descriptors)
    require(len(backing)==6 and sum(backing.values())==total and set(all_views)=={n for g in config.kv_cache_groups for n in g.layer_names},'allocation partition mismatch')
    baseline=total
    require(total==17913856000,'campaign arena total differs')
    require([x['blocks'] for x in arena_reports]==[257, 257, 257, 257, 129, 42113] and [x['gpu_bytes'] for x in arena_reports]==[1263206400, 1263206400, 1263206400, 105267200, 3760128, 14015209472],'campaign per-group arena differs')
    old.LAST_PLAN=dict(rank=rank,blocks=TOTAL,source_layers=13,source_gpu_bytes=0,source_blocks=COUNTS[5]+1,
                       original_bytes=baseline,gpu_bytes=total,planned_gpu_bytes=total,groups=detail,
                       gpu_layers=len(all_views)-13,mixed_groups=1,arenas=arena_reports)
    print('STAGE7C_PHYSICAL_PLAN',json.dumps(dict(rank=rank,logical_blocks=TOTAL,source_blocks=COUNTS[5]+1,bytes=total,arenas=arena_reports)),flush=True)
    return all_views

class GroupZeroer:
    def __init__(self,device,groups,kernel_sizes,context,reset=None):
        # Separate allocations no longer alias. Only the owning group is zeroed.
        self.zeroers=[KVBlockZeroer(device,[g for g in groups if g.kv_cache_group_id==i],kernel_sizes,context,COUNTS[i]+1) for i in range(6)]
        self.reset=reset
    def zero_block_ids(self,ids):
        per_group=split_zero(ids)
        from .stage8pc2_eviction_worker import before_reset, after_reset
        ticket=before_reset(ids)
        if self.reset is not None:self.reset(per_group[5])
        for z,local_ids in zip(self.zeroers,per_group):
            z.zero_block_ids(local_ids)
        after_reset(ticket)

def build_zeroer(runner):
    from .stage7_host import reset_blocks
    groups=[g for gs in runner.attn_groups+getattr(runner.speculator,'attn_groups',[]) for g in gs]
    require({g.kv_cache_group_id for g in groups}==set(range(6)),'zeroer group coverage')
    return GroupZeroer(runner.device,groups,runner.kernel_block_sizes,runner.compilation_config.static_forward_context,reset_blocks)
