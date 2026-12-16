"""Build trace_kernel.cu in memory with NVRTC, launch on the current torch stream."""
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import torch
from torch.autograd.function import once_differentiable

Ptr = ct.c_void_p


def check(status):
    if status:
        raise RuntimeError(f"CUDA driver or NVRTC error {status}")


class Module:
    def __init__(self,device):
        if os.name=='nt':
            lib = Path(torch.__file__).parent/'lib'
            rtc = ct.CDLL(str(next(lib.glob('nvrtc64_*_0.dll'))))
            self.driver = ct.WinDLL('nvcuda.dll')
        else:
            rtc = ct.CDLL('libnvrtc.so.12')
            self.driver = ct.CDLL('libcuda.so.1')
        torch.cuda.init()
        major,minor = torch.cuda.get_device_capability(device)
        if major<6:
            raise ValueError('Requires native FP64 atomicAdd')
        source = Path(__file__).with_name('trace_kernel.cu').read_bytes()
        options = (ct.c_char_p*2)(b'--std=c++17',f'--gpu-architecture=sm_{major}{minor}'.encode())
        program = Ptr()
        check(rtc.nvrtcCreateProgram(ct.byref(program),source,b'trace_kernel.cu',0,None,None))
        size = ct.c_size_t()
        try:
            code = rtc.nvrtcCompileProgram(program,len(options),options)
            if code:
                check(rtc.nvrtcGetProgramLogSize(program,ct.byref(size)))
                log = ct.create_string_buffer(size.value)
                check(rtc.nvrtcGetProgramLog(program,log))
                raise RuntimeError(log.value.decode())
            check(rtc.nvrtcGetCUBINSize(program,ct.byref(size)))
            cubin = ct.create_string_buffer(size.value)
            check(rtc.nvrtcGetCUBIN(program,cubin))
        finally:
            rtc.nvrtcDestroyProgram(ct.byref(program))
        self.handle = Ptr()
        check(self.driver.cuModuleLoadData(ct.byref(self.handle),cubin))
        self.funcs = {}
        for tag in ('lens','lens_bs','xy','xy_bs'):
            for prefix in ('f_','b_'):
                f = Ptr()
                check(self.driver.cuModuleGetFunction(ct.byref(f),self.handle,(prefix+tag).encode()))
                self.funcs[prefix+tag] = f

    def launch(self,name,count,*args):
        values = [Ptr(t.data_ptr()) if t is not None else Ptr() for t in args]+[ct.c_int(count)]
        params = (Ptr*len(values))(*(ct.addressof(v) for v in values))
        stream = Ptr(torch.cuda.current_stream().cuda_stream)
        check(self.driver.cuLaunchKernel(self.funcs[name],(count+127)//128,1,1,128,1,1,0,stream,params,None))


@lru_cache(None)
def module(index):
    with torch.cuda.device(index):
        return Module(index)


class Trace(torch.autograd.Function):
    @staticmethod
    def forward(ctx,c,model):
        xy,path = model.evaluate(c,True)
        ctx.model = model
        ctx.save_for_backward(c,path)
        return xy

    @staticmethod
    @once_differentiable
    def backward(ctx,upstream):
        c,path = ctx.saved_tensors
        m = ctx.model
        grad = torch.zeros_like(c)
        m.module.launch('b_'+m.tag(c),m.count,c,m.cfg,path,upstream.contiguous(),grad)
        return grad,None


class KernelSystem:
    """Fixed rays. Only the first surface, or single mirror, is trainable."""
    def __init__(self,m):
        self.lens = m.lens
        self.loss = m.loss
        self.p,self.d = (t.contiguous() for t in m.rays)
        self.count = self.p.numel()//3
        if not self.p.is_cuda or self.p.dtype!=torch.float64 or self.d.shape!=self.p.shape:
            raise ValueError('CUDA double-precision rays required')
        if self.count%32 or (self.lens and self.p.shape[:2]!=(3,3)):
            raise ValueError('Full warps and the Experiment 10 field/color layout required')
        self.cfg = (torch.cat([v.flatten() for v in (*m.faces,*m.indices_ratio)]
                              +[v[2:] for v in m.shifts]) if self.lens else m.c.new_zeros(1))
        self.module = module(self.p.device.index)

    def tag(self,c):
        return ('lens' if self.lens else 'xy')+('_bs' if c.ndim==2 else '')

    def evaluate(self,c,save):
        if (c.shape not in ((6 if self.lens else 66,),(64,64)) or c.device!=self.p.device
                or c.dtype!=torch.float64 or not c.is_contiguous()
                or torch.cuda.current_device()!=c.device.index):
            raise ValueError('Expected contiguous coefficients on the active device')
        xy = c.new_empty((*self.p.shape[:-1],2))
        path = c.new_empty((6 if self.lens else 1,self.count,7)) if save else None
        self.module.launch('f_'+self.tag(c),self.count,self.p,self.d,c,self.cfg,xy,path)
        return xy,path

    def detector(self,c):
        if torch.is_grad_enabled() and c.requires_grad:
            return Trace.apply(c,self)
        return self.evaluate(c,False)[0]
