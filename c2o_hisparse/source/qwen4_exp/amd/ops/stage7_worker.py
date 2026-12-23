"""Only primitive, named RPCs; no serialized Python callables."""

class Stage7WorkerExtension:
    def c2o_stage7_status(self):
        import torch
        from .stage7_host import STATES
        return {'rank': int(torch.cuda.current_device()), 'open': len(STATES)}

    def c2o_stage7b_allocation(self):
        from .stage7b_allocator import LAST_PLAN,EXPECTED
        from .stage7_host import require
        require(LAST_PLAN is not None,'allocator not invoked')
        runner=self.model_runner
        ctx=runner.compilation_config.static_forward_context
        require(all(ctx[name].kv_cache.device.type=='meta' for name in EXPECTED),'source bound to real storage')
        require(all(t.device.type=='cuda' for t in runner.kv_caches),'non-GPU cache in GPU list')
        report=dict(LAST_PLAN)
        report['bound_meta_layers']=sum(ctx[name].kv_cache.device.type=='meta' for name in EXPECTED)
        return report

    def c2o_stage7_cleanup(self):
        from .stage7_host import cleanup_worker
        return cleanup_worker(self)

    def c2o_stage8p6_numa_audit(self):
        import torch
        from .stage7_host import STATES
        from .stage8p6_numa import audit_pool, snapshot
        torch.cuda.synchronize()
        rank=int(torch.cuda.current_device());snap=snapshot()
        return dict(rank=rank,pools=[dict(layer=s.name,**audit_pool(s.lib,s.handle,rank,'paired',snap)) for s in STATES.values()])

    def c2o_stage8_profile_flush(self):
        from .stage8_profile import flush
        return flush()

    def c2o_stage8pc2_audit(self):
        import torch
        return dict(rank=int(torch.cuda.current_device()),**self.model_runner._pc2_stats)

    def c2o_stage8p8m_b_audit(self):
        import torch
        from vllm.model_executor.layers.fused_moe.stage8p8m_chunk import STATS
        from vllm.v1.worker.workspace import current_workspace_manager
        torch.cuda.synchronize()
        wm=current_workspace_manager()
        free,total=torch.cuda.mem_get_info()
        return dict(rank=int(torch.cuda.current_device()), **STATS, workspace_manager_bytes=sum(wm._workspace_size_bytes(w) for w in wm._current_workspaces), free_hbm_bytes=free, total_hbm_bytes=total, peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(), peak_torch_reserved_bytes=torch.cuda.max_memory_reserved())

    def c2o_stage9b_live_scratch_audit(self):
        import torch
        from .stage7_host import SCRATCH_AUDIT, PREFILL_GROUP_SLOTS
        torch.cuda.synchronize()
        def snapshot():
            free,total=torch.cuda.mem_get_info()
            return dict(free_hbm_bytes=int(free),total_hbm_bytes=int(total),
                        allocated_bytes=int(torch.cuda.memory_allocated()),
                        reserved_bytes=int(torch.cuda.memory_reserved()))
        before=snapshot()
        trim=before['free_hbm_bytes']<4*2**30
        if trim:
            # Called only by the offline driver at a completed-wave boundary.
            # Releases unused PyTorch allocator blocks, never live tensors.
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        after=snapshot()
        return dict(rank=int(torch.cuda.current_device()),group_slots=PREFILL_GROUP_SLOTS,
                    free_hbm_bytes=after['free_hbm_bytes'],total_hbm_bytes=after['total_hbm_bytes'],
                    before_trim=before,after_trim=after,trim_attempted=trim,
                    layers={name:dict(stats) for name,stats in SCRATCH_AUDIT.items()})

    def c2o_stage11a_ple_audit(self,mode):
        # Read the actual loaded model. No communication between GPUs here.
        import hashlib,inspect,torch
        from vllm.distributed import get_tp_group,get_etp_group
        from vllm.models.qwen4_exp.amd.ple_layer import Qwen4ExpNGramEmbedding
        from vllm.models.qwen4_exp.common.ngram_embedding import (Qwen4ExpPLEDeviceEmbedding,Qwen4ExpPLEPinnedHostEmbedding,Qwen4ExpPLEUnquantizedEmbeddingMethod)
        rank=int(torch.cuda.current_device());torch.cuda.synchronize()
        tp,etp=get_tp_group(),get_etp_group()
        assert tp.world_size==etp.world_size==8 and tp.rank_in_group==etp.rank_in_group==rank
        found=[]
        with torch.inference_mode():
            for name,module in self.model_runner.get_model().named_modules():
                if not isinstance(module,Qwen4ExpNGramEmbedding):continue
                e=module.ngram_embedding;w=e.weight;expected=Qwen4ExpPLEPinnedHostEmbedding if mode=='pinned' else Qwen4ExpPLEDeviceEmbedding
                assert type(e) is expected and type(e.embedding_method) is Qwen4ExpPLEUnquantizedEmbeddingMethod,(name,type(e),type(e.embedding_method))
                assert e.tp_size==8 and e.etp_data_parallel_size==1 and w.dtype==torch.bfloat16 and w.ndim==2 and w.is_contiguous()
                assert w.device.type==('cpu' if mode=='pinned' else 'cuda') and bool(w.is_pinned())==(mode=='pinned')
                start=int(e.shard_indices.org_vocab_start_index);end=int(e.shard_indices.org_vocab_end_index)
                assert 0<=start<end<=int(e.org_vocab_size) and end-start<=w.shape[0] and e.embedding_dim==w.shape[1]
                # Cover the beginning, end, and deterministic interior rows of the real checkpoint shard.
                rel=sorted({(end-start-1)*i//63 for i in range(64)})
                local=torch.tensor(rel,dtype=torch.long,device=w.device)
                expected_rows=w.detach().index_select(0,local).cpu().contiguous()
                assert torch.isfinite(expected_rows).all().item()
                checksum=hashlib.sha256(expected_rows.view(torch.int16).numpy().tobytes()).hexdigest()
                dev=torch.device('cuda',rank)
                ids=torch.tensor([start+x for x in rel]+[start-1,end,start],dtype=torch.long,device=dev).view(-1,1)
                mask=(ids.flatten()>=start)&(ids.flatten()<end)
                if mode=='pinned':
                    assert e._uva_weight.device==dev and e._uva_weight.shape==w.shape and e._uva_weight.dtype==w.dtype
                    got=e._lookup(ids).view(-1,w.shape[1]).cpu().contiguous()
                else:
                    # Use the actual embedding method with rank-local indices, before existing TP reduction.
                    local_ids=torch.where(mask,ids.flatten()-start,0)
                    got=e.embedding_method.embedding(e,local_ids).masked_fill(~mask[:,None],0).cpu().contiguous()
                oracle=torch.cat((expected_rows,torch.zeros((2,w.shape[1]),dtype=w.dtype),expected_rows[:1]),dim=0)
                assert torch.equal(got.view(torch.int16),oracle.view(torch.int16)),(name,'raw PLE lookup mismatch')
                # Diagnostic only: identify VMAs overlapping the pinned weight. Do not claim exact placement for a shared VMA.
                numa=[]
                if mode=='pinned':
                    from pathlib import Path
                    lo=w.data_ptr();hi=lo+w.numel()*w.element_size()
                    maps=Path('/proc/self/maps').read_text().splitlines();nmap={x.split()[0]:x for x in Path('/proc/self/numa_maps').read_text().splitlines() if x.strip()}
                    for line in maps:
                        a,b=(int(x,16) for x in line.split()[0].split('-'))
                        if a<hi and b>lo:numa.append(dict(overlap_bytes=min(hi,b)-max(lo,a),vma_bytes=b-a,numa_maps=nmap.get(f'{a:x}','')))
                found.append(dict(name=name,backend=type(e).__name__,shape=list(w.shape),dtype=str(w.dtype),weight_bytes=w.numel()*w.element_size(),device=w.device.type,pinned=bool(w.is_pinned()),vocab_start=start,vocab_end=end,vocab_size=int(e.org_vocab_size),tp_size=e.tp_size,etp_dp_size=e.etp_data_parallel_size,reduce_results=bool(e.reduce_results),sequence_parallel=bool(module.use_sequence_parallel),reduce_scatter=bool(module.use_reduce_scatter),ngram_heads=int(module.ngram_heads),embedding_dim=int(module.embedding_dim),sampled_rows=len(rel),sample_sha256=checksum,raw_lookup_exact=True,numa_vmas=numa))
        assert len(found)==1,('unexpected PLE layer count',found)
        torch.cuda.synchronize();free,total=torch.cuda.mem_get_info()
        return dict(rank=rank,mode=mode,layers=found,free_hbm_bytes=int(free),total_hbm_bytes=int(total),allocated_bytes=int(torch.cuda.memory_allocated()),reserved_bytes=int(torch.cuda.memory_reserved()))

    def c2o_stage11a_ple_comm_start(self):
        # Observe existing GroupCoordinator calls only while the PLE n-gram module runs.
        # This instrumentation is removed before every timed wave.
        import functools,torch
        from vllm.distributed import get_tp_group,get_etp_group
        from vllm.models.qwen4_exp.amd.ple_layer import Qwen4ExpNGramEmbedding
        rank=int(torch.cuda.current_device());tp,etp=get_tp_group(),get_etp_group()
        assert not getattr(self,'_stage11a_probe',None) and tp.world_size==etp.world_size==8
        active=[];records=[];originals=[];handles=[]
        def make_wrapper(op,original):
            @functools.wraps(original)
            def observed(group,*args,**kwargs):
                if active:
                    assert group is tp or group is etp,('unexpected PLE group',op)
                    ts=[x for x in args if isinstance(x,torch.Tensor)]+[x for x in kwargs.values() if isinstance(x,torch.Tensor)]
                    assert len(ts)==1,('unrecognized collective signature',op)
                    t=ts[0];kind='TP_ETP' if group is tp and group is etp else 'TP' if group is tp else 'ETP'
                    active[-1]['ops'].append(dict(op=op,group=kind,world_size=int(group.world_size),shape=list(t.shape),dtype=str(t.dtype),bytes=t.numel()*t.element_size(),scalar_args=[x for x in args if type(x) in (int,bool)],scalar_kwargs={k:v for k,v in kwargs.items() if type(v) in (int,bool)}))
                return original(group,*args,**kwargs)
            return observed
        def before(name):
            def hook(module,args):
                assert not active and len(args)>=1 and isinstance(args[0],torch.Tensor)
                active.append(dict(layer=name,input_tokens=int(args[0].numel()),ops=[]))
            return hook
        def after(module,args,output):
            assert len(active)==1
            row=active.pop();assert row['input_tokens']>0
            records.append(row)
        try:
            for cls in {type(tp),type(etp)}:
                for op in ('all_reduce','all_gather','reduce_scatter'):
                    original=getattr(cls,op,None);assert callable(original),('missing group method',op)
                    originals.append((cls,op,original,op in cls.__dict__))
                    setattr(cls,op,make_wrapper(op,original))
            for name,module in self.model_runner.get_model().named_modules():
                if isinstance(module,Qwen4ExpNGramEmbedding):
                    handles.extend([module.register_forward_pre_hook(before(name)),module.register_forward_hook(after)])
            assert len(handles)==2
            self._stage11a_probe=(active,records,originals,handles)
        except BaseException:
            for h in handles:h.remove()
            for cls,op,original,owned in reversed(originals):
                if owned:setattr(cls,op,original)
                else:delattr(cls,op)
            raise
        return dict(rank=rank,active=True)

    def c2o_stage11a_ple_comm_stop(self):
        import torch
        rank=int(torch.cuda.current_device());active,records,originals,handles=self._stage11a_probe
        for h in handles:h.remove()
        for cls,op,original,owned in reversed(originals):
            if owned:setattr(cls,op,original)
            else:delattr(cls,op)
        self._stage11a_probe=None
        assert not active and records and any(r['ops'] for r in records),('no observable PLE collective',records)
        return dict(rank=rank,records=records,restored=True)

    def capacity_preallocate(self):
        """Initialize every target and MTP pool before any request executes."""
        import torch
        from .stage7_host import state_for,STATES
        from vllm.v1.core.stage7c_pool import EXPECTED,COUNTS
        ctx=self.model_runner.compilation_config.static_forward_context
        for name in sorted(EXPECTED):
            layer=ctx[name];merged=layer.kv_cache.transpose(1,2)
            assert merged.shape==(COUNTS[5]+1,400,1,512) and merged.device.type=='meta'
            state_for(layer,merged)
        assert set(STATES)==EXPECTED
        return self.c2o_stage8p6_numa_audit()

    def capacity_release_unused(self):
        import torch
        torch.cuda.synchronize();before=torch.cuda.memory_allocated()
        torch.cuda.empty_cache();torch.cuda.synchronize()
        assert torch.cuda.memory_allocated()==before
        return dict(rank=int(torch.cuda.current_device()),allocated_bytes=before,free_hbm_bytes=int(torch.cuda.mem_get_info()[0]))

    def stage12_allocate_layer(self,name):
        import torch
        from .stage7_host import state_for,STATES
        from vllm.v1.core.stage7c_pool import EXPECTED,COUNTS
        assert name in EXPECTED and name not in STATES
        layer=self.model_runner.compilation_config.static_forward_context[name]
        merged=layer.kv_cache.transpose(1,2)
        assert merged.shape==(COUNTS[5]+1,400,1,512) and merged.device.type=='meta'
        state=state_for(layer,merged);torch.cuda.synchronize()
        return dict(rank=int(torch.cuda.current_device()),layer=name,pool=dict(layer=name,**state.numa_audit),open=len(STATES),free_hbm_bytes=int(torch.cuda.mem_get_info()[0]))

    def stage12_metrics(self,reset=False):
        import torch
        torch.cuda.synchronize();free,total=torch.cuda.mem_get_info()
        row=dict(rank=int(torch.cuda.current_device()),free_hbm_bytes=int(free),total_hbm_bytes=int(total),allocated_bytes=int(torch.cuda.memory_allocated()),reserved_bytes=int(torch.cuda.memory_reserved()),peak_allocated_bytes=int(torch.cuda.max_memory_allocated()),peak_reserved_bytes=int(torch.cuda.max_memory_reserved()))
        if reset:torch.cuda.reset_peak_memory_stats()
        return row
