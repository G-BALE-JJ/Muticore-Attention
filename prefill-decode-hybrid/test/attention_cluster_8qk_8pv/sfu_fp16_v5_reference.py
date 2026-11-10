"""Independent packed PWL contract: endpoint rounding, Q0.8 truncation, FP16 output.

Computes coefficients analytically; does not read the generated C++ ROM.
"""
import numpy as np
from sfu_fp16_v4_reference import rmsnorm


def interpolate(x, lo, hi, function):
    x=np.asarray(x,dtype=np.float16).astype(np.float64)
    u=(x-lo)*1024/(hi-lo)
    index=np.clip(np.floor(u),0,1023)
    left=lo+index*(hi-lo)/1024
    y0=function(left).astype(np.float16).astype(np.float64)
    y1=function(left+(hi-lo)/1024).astype(np.float16).astype(np.float64)
    delta=(y1-y0).astype(np.float16).astype(np.float64)
    t=np.floor(np.minimum(u-index,255/256)*256)/256
    t=np.where(x==hi,1.,t)
    return (y0+delta*t).astype(np.float16)


def silu_lut(x):
    x=np.asarray(x,dtype=np.float16)
    clipped=np.clip(x,-8,8)
    y=interpolate(clipped,-8,8,lambda v:v/(1+np.exp(-v)))
    return np.where(x < -8,np.float16(0),np.where(x>8,x,y)).astype(np.float16)


def exp_lut(x):
    x=np.asarray(x,dtype=np.float16)
    neg=interpolate(np.clip(x,-10,0),-10,0,np.exp)
    pos=interpolate(np.clip(x,0,11),0,11,np.exp)
    return np.where(x < -10,0,np.where(x > 11,np.inf,np.where(x<0,neg,pos))).astype(np.float16)


class ReferenceContract:
    version='sfu-fp16-v5'
    def rms(self,x,gamma):return rmsnorm(x,gamma).astype('<f2')
    def silu(self,x):return silu_lut(x)
