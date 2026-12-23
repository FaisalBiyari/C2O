"""Physical Mamba capacity is independent of position-indexed table width."""
from vllm.v1.core.stage7c_pool import require,COUNTS


def physical_per_request(gid,spec,cfg,max_len):
    from vllm.v1.kv_cache_interface import MambaSpec,UniformTypeKVCacheSpecs
    width=spec.max_num_blocks_per_req(cfg,max_len)
    if gid<4 and cfg.cache_config.enable_prefix_caching:
        inner=spec.first_spec if isinstance(spec,UniformTypeKVCacheSpecs) else spec
        require(isinstance(inner,MambaSpec) and inner.block_size==400 and inner.mamba_cache_mode=='align','PC2 Mamba geometry')
        require(inner.num_speculative_blocks==2 and inner.num_prefill_checkpoint_blocks in (0,1),'PC2 Mamba scratch contract')
        page=spec.page_size_bytes;memory=spec.max_memory_usage_bytes(cfg)
        require(page>0 and memory%page==0,'PC2 Mamba physical page arithmetic')
        physical=memory//page
        require(physical==2+inner.num_speculative_blocks+inner.num_prefill_checkpoint_blocks and width>=physical,'PC2 Mamba table/physical mismatch')
    else:
        physical=width
    require(physical>0 and 32*(physical+3)<=COUNTS[gid],f'group {gid} insufficient physical pilot headroom: {physical}')
    return dict(group=gid,table_width=width,physical_per_request=physical,usable_pages=COUNTS[gid],conservative_active_bound=32*(physical+3))
