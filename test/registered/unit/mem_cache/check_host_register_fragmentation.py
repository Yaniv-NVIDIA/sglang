import ast,math,types,logging
from pathlib import Path
src=(Path(__file__).resolve().parents[4] / "python/sglang/srt/mem_cache/pool_host/common.py").read_text()
tree=ast.parse(src)
fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="_cuda_host_register")
code=compile(ast.Module(body=[fn],type_ignores=[]),"<registration>","exec")
logging.disable(logging.CRITICAL)
M=1024**2
class Buffer:
 def __init__(self,size): self.size=size
 def data_ptr(self): return 4*1024**3
 def numel(self): return self.size
 def element_size(self): return 1
class CUDA:
 def __init__(self,fail): self.calls=[];self.ok=[];self.fail=fail;self.cleared=0
 def cudaHostRegister(self,p,n,f):
  self.calls.append((p,n))
  if self.fail(p,n): return 1
  self.ok.append((p,n));return 0
 def cudaGetLastError(self): self.cleared+=1;return 1
 def cudaGetErrorString(self,e): return "invalid argument"
def run(size,grid,fail=lambda p,n:False,huge=2*M,expect_fail=False):
 c=CUDA(fail);rollback=[]
 ns=dict(torch=types.SimpleNamespace(Tensor=object,cuda=types.SimpleNamespace(cudart=lambda:c,synchronize=lambda:None)),math=math,envs=types.SimpleNamespace(SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=types.SimpleNamespace(get=lambda:256)),tensor_uses_hugepage=lambda b:bool(huge),hugepage_size_requested=lambda:huge,_CUDA_HOST_REGISTERED_RANGES_ATTR="ranges",_mlock_host_buffer=lambda b:None,_cuda_host_unregister_ranges=lambda c,r,operation:rollback.extend(r) or [],logger=logging.getLogger("test"))
 exec(code,ns); b=Buffer(size)
 try: ns["_cuda_host_register"](b,grid);assert not expect_fail
 except RuntimeError: assert expect_fail; assert rollback==c.ok; return
 align=math.lcm(grid,huge or 1) if grid else max(size,1)
 ranges=b.ranges
 assert sum(n for p,n in ranges)==math.ceil(size/(huge or 1))*(huge or 1)
 assert all((p-b.data_ptr())%align==0 for p,n in c.calls)
 assert all(n<=max(512*M,align) for p,n in c.calls)
 assert all(p+n==q for (p,n),(q,k) in zip(ranges,ranges[1:]))
run(9*10**9,32768)
run(9*10**9,32768,fail=lambda p,n:n>128*M)
run(3*1024**3,301*M)
run(2*1024**3,513*M)
run(2*1024**3,32768,fail=lambda p,n:p>=4*1024**3+512*M,expect_fail=True)
run(1024**3,None)
print("PASS 6 registration scenarios: cap, aligned retries, oversized grids, rollback, no-granularity")
