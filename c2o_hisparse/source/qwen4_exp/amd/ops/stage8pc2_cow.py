"""Stage 8PC2-B1 copy helpers. Not hooked into live model execution yet."""
from collections import defaultdict
import ctypes as ct
from vllm.v1.core.stage7c_pool import COUNTS,owner,local,require,EXPECTED


def plan_copies(copies,zero_ids):
    """All IDs are GLOBAL. Retain them until group routing is complete."""
    pairs=list(copies);zeros=set(zero_ids or ())
    for b in zeros:owner(b)
    srcs=set();dsts=set();out=defaultdict(list)
    for a,b in pairs:
        g=owner(a);require(g==owner(b) and g!=4,'cross-group or noncacheable-ring copy')
        require(a!=b and b not in dsts,'duplicate destination or self-copy')
        require(a not in zeros,'source scheduled for reset')
        # Every destination is a newly allocated physical page. Group 5 must
        # appear in the reset list; recurrent destinations need not be zeroed.
        require(g!=5 or b in zeros,'host destination missing reset')
        srcs.add(a);dsts.add(b);out[g].append((local(g,a),local(g,b)))
    require(not srcs&dsts,'copy chain / overlapping endpoint set')
    return dict(out)


def gpu_blocks(caches,g):
    """One exact BLNHC block-major backing; leave the ROCm alignment tail alone."""
    import torch
    n=COUNTS[g]+1
    real=[t for t in caches if t.device.type!='meta']
    require(real and all(t.device.type=='cuda' and t.shape[0]==n for t in real),'GPU arena geometry')
    first=real[0];storage=first.untyped_storage();size=storage.nbytes()
    step=first.stride(0)*first.element_size()
    require(step>0 and 0<=size-n*step<4096,'GPU arena not block-major or unexpected padding')
    require(all(t.device==first.device and t.untyped_storage().data_ptr()==storage.data_ptr() and t.untyped_storage().nbytes()==size and t.stride(0)*t.element_size()==step and 0<=t.storage_offset()*t.element_size()<step for t in real),'GPU arena ownership/stride')
    raw=torch.empty(0,dtype=torch.uint8,device=first.device);raw.set_(storage)
    require(raw.numel()==size,'raw arena byte count')
    return raw[:n*step].view(n,step)


def copy_gpu_blocks(blocks,pairs):
    # Validate the entire local batch before mutation, then copy immutable
    # sources to fresh destinations. No page-wide temporary for all copies.
    n=len(blocks);src={a for a,b in pairs};dst={b for a,b in pairs}
    require(len(dst)==len(pairs) and not src&dst and all(0<x<n for x in src|dst),'invalid local copy list')
    for a,b in pairs:blocks[b].copy_(blocks[a])


def copy_host_page(s,src,dst):
    from .stage7_host import ptr,stream,check
    require(s.pending is None and s.overlap is None and s.page==400,'pending transaction or wrong page geometry')
    require(0<src<s.pages and 0<dst<s.pages and src!=dst,'invalid host copy endpoints')
    fn=s.lib.stage8pc2_copy_page;fn.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p];fn.restype=ct.c_int
    check(fn(s.handle,src,dst,s.page,ptr(s.write_error),stream(s.device)),'host CoW launch')
    require(s.write_error.item()==0,'host CoW requires fresh destination and initialized source')
