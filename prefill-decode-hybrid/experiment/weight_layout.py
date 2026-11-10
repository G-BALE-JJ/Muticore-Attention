"""In-place static [N,K] -> [N/64,K/64,N64,K64] weight permutation.

Only full tiles are packed. This is host input preparation, with no extra
runtime storage, simulated arithmetic, or change to K accumulation order.
"""
import numpy as np


def pack_nk(values):
    n, k = values.shape
    if n % 64 or k % 64:
        raise ValueError('weight packing requires complete 64x64 tiles')
    return values.reshape(n//64,64,k//64,64).transpose(0,2,1,3).copy().reshape(n,k)


def unpack_nk(values, n, k):
    return values.reshape(n//64,k//64,64,64).transpose(0,2,1,3).copy().reshape(n,k)


def candidates(program):
    tensors = program.names.items() if hasattr(program, 'names') else program.checks
    for name, tensor in tensors:
        if name != 'lm_head' and not (name.startswith('l') and name.rsplit('.',1)[-1] in
                                       ('q','k','v','o','gate','up','down')):
            continue
        n, k = tensor.rows, tensor.cols
        if n % 64 or k % 64:
            continue
        jobs = [t for t in program.tasks if t[3] == 1 and t[16] == 0 and
                tensor.address <= t[5] < tensor.address + n*k*2]
        if not jobs or any(t[9] != k or t[8] % 64 or
                           (t[5]-tensor.address) % (64*k*2) for t in jobs):
            continue
        yield name, tensor, jobs


def prepare(program):
    packed = []
    for name, tensor, jobs in candidates(program):
        n, k = tensor.rows, tensor.cols
        for buf in (program.initial, program.golden):
            raw = np.ndarray((n,k), dtype='<u2', buffer=buf, offset=tensor.address)
            raw[:] = pack_nk(raw)
        for task in jobs:
            task[38] = 1
        packed.append(name)
    program.config['packed_weight_tensors'] = packed


def prepare_files(program, image, golden):
    """Replay the same independent oracle; permute only static input bytes."""
    import mmap
    packed = []
    with open(image, 'r+b') as a, open(golden, 'r+b') as b:
        with mmap.mmap(a.fileno(), 0) as initial, mmap.mmap(b.fileno(), 0) as expected:
            for name, tensor, jobs in candidates(program):
                n, k = tensor.rows, tensor.cols
                # Work a single 64-N stripe at a time to keep host memory bounded.
                for offset in range(0,n,64):
                    address = tensor.address + offset*k*2
                    for buf, header in ((initial,32),(expected,0)):
                        raw=np.ndarray((64,k),dtype='<u2',buffer=buf,offset=header+address)
                        raw[:]=pack_nk(raw)
                        del raw
                for task in jobs:
                    task[38]=1
                packed.append(name)
    program.config['packed_weight_tensors']=packed
