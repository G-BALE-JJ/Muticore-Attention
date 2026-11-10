"""Software-only N partitioning over fixed workers and their 64 native TUs."""
def partition_n(columns, workers, mapping='parallel_n_prefetch', tu_limit=64):
    if columns <= 0 or workers <= 0 or not 1 <= tu_limit <= 64:
        raise ValueError('positive dimensions and TU limit 1..64 required')
    if mapping not in ('serial_n','parallel_n','parallel_n_prefetch'):
        raise ValueError('unknown Decode mapping')
    tiles=(columns+63)//64
    per_worker=1 if mapping=='serial_n' else min(tu_limit,max(1,(tiles+workers-1)//workers))
    width=64*per_worker
    return [(job%workers,start,min(width,columns-start))
            for job,start in enumerate(range(0,columns,width))]
