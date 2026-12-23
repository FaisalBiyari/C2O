"""Experimental worker-only repacking, keeping original scheduler IDs.
Meta descriptors are deliberately storage-free; never pass them to GPU kernels.
Mixed cache groups remain intact for scheduling and metadata. Only a private
allocation plan drops the exact historical QSA owners.
"""
import json
import os
from dataclasses import replace
from pathlib import Path
import torch
from vllm.v1.core.kv_cache_planning import (
    _get_kv_cache_bytes_per_block, get_kv_cache_config_from_groups,
)
from vllm.v1.kv_cache_interface import FullAttentionSpec, MLAAttentionSpec, UniformTypeKVCacheSpecs
from vllm.v1.worker.utils import allocate_kv_cache

EXPECTED={f'language_model.model.layers.{i}.self_attn.attn' for i in range(3,48,4)}|{'mtp.layers.48.self_attn.attn'}
LAST_PLAN=None

def require(ok,msg):
    if not ok: raise RuntimeError('STAGE7B: '+msg)

def per_layer(group,name):
    spec=group.kv_cache_spec
    return spec.kv_cache_specs[name] if isinstance(spec,UniformTypeKVCacheSpecs) else spec

def describe(config,kernel_sizes):
    return dict(blocks=config.num_blocks,groups=[dict(group=i,block_size=g.kv_cache_spec.block_size,
        kernel_size=kernel_sizes[i],group_spec=type(g.kv_cache_spec).__name__,
        layers=[dict(name=name,source=name in EXPECTED,spec=type(per_layer(g,name)).__name__,
                     page_bytes=per_layer(g,name).page_size_bytes,
                     spec_repr=repr(per_layer(g,name))) for name in g.layer_names])
        for i,g in enumerate(config.kv_cache_groups)],
        tensors=[dict(size=t.size,layers=list(t.layers),offset=t.offset,
                      block_stride=t.block_stride,layer_stride=t.layer_stride,
                      host_resident=t.host_resident) for t in config.kv_cache_tensors])

def partition(config):
    sources=[]; others=[]; seen=set(); detail=[]
    for gid,group in enumerate(config.kv_cache_groups):
        names=list(group.layer_names); name_set=set(names)
        require(names and len(names)==len(name_set) and not (seen&name_set),'empty/duplicate group')
        seen|=name_set
        require(not group.host_resident,'unexpected upstream host group')
        spec=group.kv_cache_spec
        if isinstance(spec,UniformTypeKVCacheSpecs):
            require(set(spec.kv_cache_specs)==name_set,'group spec/owner mismatch')
        hit=[name for name in names if name in EXPECTED]
        keep=[name for name in names if name not in EXPECTED]
        for name in hit:
            sources.append((gid,name,per_layer(group,name)))
        if keep:
            # Preserve the wrapper and every original per-layer spec, with
            # the same ordering and flags. Never mutate the scheduler config.
            reduced_spec=spec
            if isinstance(spec,UniformTypeKVCacheSpecs):
                reduced_spec=replace(spec,kv_cache_specs={name:ls for name,ls in spec.kv_cache_specs.items() if name in keep})
            others.append((gid,replace(group,layer_names=keep,kv_cache_spec=reduced_spec)))
        detail.append(dict(group=gid,source_layers=hit,gpu_layers=keep,
                           mixed=bool(hit and keep),block_size=spec.block_size,spec=type(spec).__name__))
    require({name for _,name,_ in sources}==EXPECTED and len(sources)==13 and others,'unexpected layer partition')
    remaining=[name for _,g in others for name in g.layer_names]
    require(len(remaining)==len(set(remaining)) and set(remaining)==seen-EXPECTED,'GPU partition mismatch')
    return sources,others,detail

def logical_cache(spec,n):
    require(isinstance(spec,FullAttentionSpec) and not isinstance(spec,MLAAttentionSpec),'QSA spec type')
    require(spec.block_size==400 and spec.num_kv_heads==1 and spec.head_size==256
            and spec.head_size_v==256 and spec.dtype==torch.bfloat16
            and spec.num_heads==1 and spec.tokens_per_state==1
            and spec.state_content_size_bytes==1024,'QSA geometry')
    return torch.empty((n,1,400,512),device='meta',dtype=torch.bfloat16)

def allocate_stage7b(config,device,vllm_config,kernel_sizes,forward_context):
    global LAST_PLAN
    require(vllm_config.model_config.enforce_eager,'eager required')
    require(not vllm_config.cache_config.enable_prefix_caching,'prefix cache forbidden')
    require(vllm_config.kv_transfer_config is None,'connector forbidden')
    require(vllm_config.attention_config.hisparse_config is None,'upstream hisparse forbidden')
    require(vllm_config.parallel_config.tensor_parallel_size==8 and vllm_config.parallel_config.pipeline_parallel_size==1,'TP8 only')
    require(vllm_config.scheduler_config.max_num_seqs==4 and vllm_config.model_config.max_model_len==16384,'bounded test only')
    require(len(kernel_sizes)==len(config.kv_cache_groups),'group/kernel count')
    rank=int(torch.cuda.current_device())
    work=Path(os.environ['C2O_HISPARSE_STAGE6_WORK'])
    # Capture actual cache specs and placements even if an allocation guard fails.
    (work/f'original-plan-rank-{rank}.json').write_text(json.dumps(describe(config,kernel_sizes),indent=2)+'\n')
    sources,others,detail=partition(config)
    print('STAGE7B_PARTITION',json.dumps(dict(rank=rank,groups=detail),sort_keys=True),flush=True)
    n=config.num_blocks;require(0<n and n*400*1024<=2**31,'host cap')
    layout=vllm_config.cache_config.get_resolved_kv_cache_layout()
    require(layout.name=='BLNHC','layout changed')
    for g in config.kv_cache_groups:
        require(set(g.layer_names)<=forward_context.keys(),'missing cache owner')
    descriptors={}
    for gid,name,spec in sources:
        require(kernel_sizes[gid]==400,'source kernel block splitting')
        owner=forward_context[name]
        require(type(owner).__name__=='Qwen4ExpQSAAttention' and owner.use_fused_qsa_prepare and owner.impl.octave_fmt is None,'unqualified QSA owner')
        descriptors[name]=logical_cache(spec,n)
    groups=[g for _,g in others]
    reduced_kernel_sizes=[kernel_sizes[i] for i,_ in others]
    bpb=_get_kv_cache_bytes_per_block(groups,layout)
    reduced=get_kv_cache_config_from_groups(vllm_config,groups,n*bpb)
    require(reduced.num_blocks==n,'scheduler block count changed')
    original_sizes={t.size for t in config.kv_cache_tensors}
    reduced_sizes={t.size for t in reduced.kv_cache_tensors}
    require(len(original_sizes)==len(reduced_sizes)==1,'not one backing per plan')
    old_raw=original_sizes.pop();old=((old_raw+4095)//4096)*4096;planned=reduced_sizes.pop()
    require(0<planned<=old,'repacked backing grew')
    (work/f'repacked-plan-rank-{rank}.json').write_text(json.dumps(describe(reduced,reduced_kernel_sizes),indent=2)+'\n')
    caches=allocate_kv_cache(reduced,device,layout,reduced_kernel_sizes)
    require(set(caches)=={name for g in groups for name in g.layer_names},'GPU partition mismatch')
    backing={t.untyped_storage().data_ptr():t.untyped_storage().nbytes() for t in caches.values()}
    require(len(backing)==1 and all(t.device==device for t in caches.values()),'GPU backing mismatch')
    actual=sum(backing.values());require(planned<=actual<=planned+4095,'unexpected allocation size')
    caches.update(descriptors)
    require({name for name,t in caches.items() if t.device.type=='meta'}==EXPECTED,'descriptor partition')
    LAST_PLAN=dict(rank=rank,blocks=n,source_layers=len(EXPECTED),source_gpu_bytes=0,
                   original_bytes=old,gpu_bytes=actual,planned_gpu_bytes=planned,groups=detail,
                   gpu_layers=len(caches)-len(EXPECTED),mixed_groups=sum(g['mixed'] for g in detail))
    print('STAGE7B_ALLOCATOR_PLAN',json.dumps(LAST_PLAN,sort_keys=True),flush=True)
    return caches
