"""Optional SIMD host oracle, independent of simulator arithmetic implementation."""
import ctypes
import hashlib
from pathlib import Path
import subprocess
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
_lib=None

def fp16_gemm(a,b,initial=None,tile=64):
    global _lib
    if initial is not None or tile!=64:raise ValueError('SIMD oracle requires zero initial and K tile 64')
    a=np.ascontiguousarray(np.asarray(a,dtype='f2'),dtype='f4')
    b=np.ascontiguousarray(np.asarray(b,dtype='f2'),dtype='f4')
    if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[0]:raise ValueError('GEMM shape mismatch')
    if _lib is None:
        src=ROOT/'experiment/reference_gemm.cpp';out=ROOT/'experiment/build/libreference_gemm.so'
        sig=out.with_suffix('.sha256');digest=hashlib.sha256(src.read_bytes()).hexdigest()
        if not out.exists() or not sig.exists() or sig.read_text()!=digest:
            out.parent.mkdir(exist_ok=True)
            subprocess.run(['g++','-O3','-shared','-fPIC','-mavx2','-mf16c','-ffp-contract=off','-fopenmp',str(src),'-o',str(out)],check=True)
            sig.write_text(digest)
        _lib=ctypes.CDLL(str(out));_lib.reference_gemm.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int]*3
    output=np.empty((a.shape[0],b.shape[1]),dtype='f4')
    _lib.reference_gemm(a.ctypes.data,b.ctypes.data,output.ctypes.data,a.shape[0],a.shape[1],b.shape[1])
    return output.astype('f8')
