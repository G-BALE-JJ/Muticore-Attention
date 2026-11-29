"""Validation-only observation of timed LTCM outputs whose HBM mirrors are elided.

Does not change the simulator/HBM image or supply any input to the runtime.
"""
import struct

def overlay(path,actual):
    data=bytearray(actual);records=0
    with (path/'resident_observed.bin').open('rb') as f:
        while True:
            header=f.read(48)
            if not header:break
            if len(header)!=48:raise AssertionError('short resident observation')
            a,r,c,rs,cs,e=struct.unpack('<6Q',header);payload=f.read(r*c*e)
            if len(payload)!=r*c*e:raise AssertionError('short resident payload')
            for row in range(r):
                if cs==e:data[a+row*rs:a+row*rs+c*e]=payload[row*c*e:(row+1)*c*e]
                else:
                    for col in range(c):data[a+row*rs+col*cs:a+row*rs+col*cs+e]=payload[(row*c+col)*e:(row*c+col+1)*e]
            records+=1
    if not records:raise AssertionError('no actual resident producer observations')
    return data
