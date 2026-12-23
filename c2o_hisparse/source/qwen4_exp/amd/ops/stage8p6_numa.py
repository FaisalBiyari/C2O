"""Audit only the guarded host KV mapping, not unrelated process allocations."""
import ctypes as ct
import re
from pathlib import Path

PCI = ('0000:31:00.0','0000:34:00.0','0000:11:00.0','0000:14:00.0',
       '0000:ae:00.0','0000:b3:00.0','0000:8e:00.0','0000:93:00.0')
NODES = (2,2,3,3,6,6,7,7)

def expected_node(rank):
    if not 0 <= rank < 8:
        raise RuntimeError('invalid NUMA rank')
    node = int(Path(f'/sys/bus/pci/devices/{PCI[rank]}/numa_node').read_text())
    if node != NODES[rank]:
        raise RuntimeError(f'GPU {rank}: unexpected PCI NUMA node {node}')
    return node

def snapshot():
    # Only the guarded, fully resident mapping is audited. The process may
    # have other allocations and HIP may split our VMA on registration.
    return (Path('/proc/self/maps').read_text(),
            Path('/proc/self/numa_maps').read_text())

def parse_range(maps, numa_maps, base, size):
    end = base + size
    if base <= 0 or size <= 0:
        raise RuntimeError('invalid host mapping range')
    numa = {int(line.split()[0],16):line.split()[1:] for line in numa_maps.splitlines() if line.strip()}
    cursor = base
    counts = {}
    segments = 0
    for line in maps.splitlines():
        fields = line.split()
        start, stop = (int(x,16) for x in fields[0].split('-'))
        if stop <= base or start >= end:
            continue
        if start != cursor or stop > end or fields[1][:2] != 'rw':
            raise RuntimeError(f'host mapping is not isolated/contiguous: {line}')
        info = numa.get(start)
        if info is None:
            raise RuntimeError(f'no numa_maps entry for {start:x}')
        pagesize = [int(x.split('=')[1])*1024 for x in info if x.startswith('kernelpagesize_kB=')]
        if len(pagesize)!=1 or pagesize[0]<=0:
            raise RuntimeError(f'unknown NUMA page size: {info}')
        bynode = {int(m[1]):int(m[2])*pagesize[0] for token in info if (m:=re.fullmatch(r'N(\d+)=(\d+)',token))}
        if sum(bynode.values()) != stop-start:
            raise RuntimeError(f'not all host bytes have audited placement: {start:x} {bynode} expected={stop-start}')
        for node,n in bynode.items():
            counts[node] = counts.get(node,0)+n
        segments += 1
        cursor = stop
    if cursor != end or sum(counts.values()) != size:
        raise RuntimeError('incomplete NUMA mapping audit')
    return counts, segments

def audit_pool(lib,handle,rank,policy='local',snap=None):
    fn = lib.stage8p6_host_range
    fn.argtypes = [ct.c_void_p,ct.POINTER(ct.c_uint64),ct.POINTER(ct.c_uint64)]
    fn.restype = ct.c_int
    addr, size = ct.c_uint64(), ct.c_uint64()
    if fn(handle,ct.byref(addr),ct.byref(size)) != 0:
        raise RuntimeError('failed to query host mapping')
    node = expected_node(rank)
    counts,segments = parse_range(*(snap if snap is not None else snapshot()),addr.value,size.value)
    local = counts.get(node,0)
    if policy=='local' and local != size.value:
        raise RuntimeError(f'nonlocal host backing rank={rank} expected={node} bytes={counts}')
    if policy not in ('local','default'):
        raise RuntimeError(f'invalid NUMA policy {policy}')
    return dict(numa_policy=policy,numa_node=node,numa_host_bytes=size.value,
                numa_local_bytes=local,numa_bytes_by_node=counts,numa_segments=segments)


# Stage 10B-B: audit each mixed placement registration, not just totals.
_stage10b_previous_audit_pool=audit_pool

def audit_pool(lib,handle,rank,policy='local',snap=None):
    if policy!='paired':
        raise RuntimeError('mixed preflight requires explicit paired policy')
    fn=lib.stage8p6_host_range
    fn.argtypes=[ct.c_void_p,ct.POINTER(ct.c_uint64),ct.POINTER(ct.c_uint64)]
    fn.restype=ct.c_int
    addr,size=ct.c_uint64(),ct.c_uint64()
    if fn(handle,ct.byref(addr),ct.byref(size))!=0:
        raise RuntimeError('failed to query paired mapping')
    node=expected_node(rank)
    other=(0,0,1,1,5,5,4,4)[rank]
    chunk=256<<20
    if size.value!=38*chunk:
        raise RuntimeError('unexpected paired pool size')
    sm=snap if snap is not None else snapshot()
    counts,segments=parse_range(*sm,addr.value,size.value)
    per=[]
    expected={}
    for c in range(38):
        want=node if (rank+c)%2==0 else other
        got,n=parse_range(*sm,addr.value+c*chunk,chunk)
        if got!={want:chunk}:
            raise RuntimeError(f'wrong physical NUMA segment rank={rank} chunk={c} got={got} expected={want}')
        per.append(dict(chunk=c,node=want,bytes=chunk,segments=n))
        expected[want]=expected.get(want,0)+chunk
    if counts!=expected:
        raise RuntimeError('paired aggregate placement mismatch')
    return dict(numa_policy='paired',numa_node=node,numa_partner=other,numa_host_bytes=size.value,
                numa_local_bytes=counts[node],numa_bytes_by_node=counts,numa_segments=segments,
                numa_chunk_placement=per)

# Campaign audit: address and byte coverage remain strict. Tiny physical-node
# drift is quantified separately; it is not described as exact NUMA locality.
def audit_pool(lib,handle,rank,policy='paired',snap=None,name=None):
    import os,json
    from capacity_runtime import CHUNK, require
    work=Path(os.environ['C2O_HISPARSE_STAGE6_WORK'])
    plan=json.loads((work/'numa-plan.json').read_text())
    # Retrieve the plan by base address recorded on first audit, or current pool.
    fn=lib.stage8p6_host_range;fn.argtypes=[ct.c_void_p,ct.POINTER(ct.c_uint64),ct.POINTER(ct.c_uint64)];fn.restype=ct.c_int
    addr,size=ct.c_uint64(),ct.c_uint64();require(fn(handle,ct.byref(addr),ct.byref(size))==0,'host range query')
    store=globals().setdefault('_CAMPAIGN_RANGES',{})
    key=(rank,addr.value)
    if key not in store:
        require(name is not None,'missing audited layer identity')
        store[key]=name
    name=store[key];intended=plan['pools'][f'{rank}:{name}']
    require(size.value==len(intended)*CHUNK,'registered size mismatch')
    sm=snap if snap is not None else snapshot();counts,n=parse_range(*sm,addr.value,size.value)
    wrong=0;cross=0;per=[]
    for i,want in enumerate(intended):
        got,vmas=parse_range(*sm,addr.value+i*CHUNK,CHUNK)
        require(all(0<=x<8 for x in got),'unrecognized physical NUMA node')
        spill=CHUNK-got.get(want,0);cross+=sum(v for k,v in got.items() if k//4!=want//4)
        require(spill<=int(os.environ.get('CAMPAIGN_NUMA_SEGMENT_DRIFT_BYTES','1048576')),'NUMA_DRIFT_EXCESS: segment')
        wrong+=spill;per.append(dict(chunk=i,intended=want,actual=got,misplaced_bytes=spill))
    require(wrong<=16*(1<<20),'NUMA_DRIFT_EXCESS: pool')
    return dict(numa_policy='capacity_planned',numa_node=expected_node(rank),numa_host_bytes=size.value,
                numa_local_bytes=counts.get(expected_node(rank),0),numa_bytes_by_node=counts,numa_segments=n,
                numa_chunk_placement=per,numa_misplaced_bytes=wrong,numa_cross_socket_bytes=cross,
                numa_exact=(wrong==0),capacity_layer=name)

# Stage12: record actual placement before imposing locality budgets.
def audit_pool(lib,handle,rank,policy='paired',snap=None,name=None):
    import os,json,time
    from capacity_runtime import CHUNK,atomic,fault,locality_level,require
    work=Path(os.environ['C2O_HISPARSE_STAGE6_WORK']);plan=json.loads((work/'numa-plan.json').read_text())
    fn=lib.stage8p6_host_range;fn.argtypes=[ct.c_void_p,ct.POINTER(ct.c_uint64),ct.POINTER(ct.c_uint64)];fn.restype=ct.c_int
    addr,size=ct.c_uint64(),ct.c_uint64();require(fn(handle,ct.byref(addr),ct.byref(size))==0,'host range query')
    store=globals().setdefault('_STAGE12_RANGES',{});key=(rank,addr.value)
    if name is not None:store[key]=name
    require(key in store,'missing registered pool identity')
    name=store[key];intended=plan['pools'][f'{rank}:{name}'];require(size.value==len(intended)*CHUNK,'registered size mismatch')
    directory=work/'numa-audits';directory.mkdir(exist_ok=True)
    filename=f'rank-{rank}-{name.replace(".","_")}.json'
    record=dict(rank=rank,pid=os.getpid(),layer=name,base=addr.value,registered_bytes=size.value,time=time.time(),status='PENDING')
    try:
        sm=snap if snap is not None else snapshot();counts,n=parse_range(*sm,addr.value,size.value)
        wrong=cross=maximum=0;per=[]
        for i,want in enumerate(intended):
            got,vmas=parse_range(*sm,addr.value+i*CHUNK,CHUNK)
            require(sum(got.values())==CHUNK and all(0<=x<8 for x in got),'incomplete physical placement')
            spill=CHUNK-got.get(want,0);remote=sum(v for k,v in got.items() if k//4!=want//4)
            wrong+=spill;cross+=remote;maximum=max(maximum,spill)
            per.append(dict(chunk=i,intended=want,actual=got,misplaced_bytes=spill,cross_socket_bytes=remote,vmas=vmas))
        level=locality_level(size.value,wrong,cross,maximum)
        result=dict(numa_policy='stage12_round_planned',numa_node=expected_node(rank),numa_host_bytes=size.value,
                    numa_local_bytes=counts.get(expected_node(rank),0),numa_bytes_by_node=counts,numa_segments=n,
                    numa_chunk_placement=per,numa_misplaced_bytes=wrong,numa_cross_socket_bytes=cross,numa_max_segment_drift=maximum,
                    numa_exact=wrong==0,numa_locality=level,capacity_layer=name)
        record.update(status='PASS' if level!='reject' else 'REJECT',audit=result);atomic(directory/filename,record)
        if level=='reject':
            for suffix,text in zip(('maps.txt','numa_maps.txt'),sm):(directory/(filename+'.'+suffix)).write_text(text)
            fault('NUMA_LOCALITY','Pool exceeds bounded locality tolerance',rank=rank,layer=name,host_bytes=size.value,misplaced_bytes=wrong,cross_socket_bytes=cross,max_segment_drift=maximum,audit_file=str(directory/filename))
        if level=='flexible':print('STAGE12_LOCALITY_FLEXIBLE',json.dumps(dict(rank=rank,layer=name,misplaced_bytes=wrong,cross_socket_bytes=cross)),flush=True)
        return result
    except BaseException as e:
        if record['status']=='PENDING':
            if 'sm' in locals():
                for suffix,text in zip(('maps.txt','numa_maps.txt'),sm):(directory/(filename+'.'+suffix)).write_text(text)
            record.update(status='ERROR',error_type=type(e).__name__,error=str(e));atomic(directory/filename,record)
            fault('NUMA_MAPPING','Cannot account for every registered host byte',rank=rank,layer=name,error=str(e),audit_file=str(directory/filename))
        raise
