"""Task mapping and scheduling across the existing workers and TUs."""
from bisect import bisect_right
from collections import defaultdict
from itertools import groupby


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


def split_n(tasks, workers):
    result=[]
    for _, wave in groupby(tasks,key=lambda t:t[0]):
        group=list(wave)
        eligible=(len(group)*2<=workers and any(t[7]>1 for t in group) and
                  all(t[2]==0 and t[3]==1 and t[16]==0 and not t[31] for t in group) and
                  sorted(t[1] for t in group)==list(range(len(group))) and
                  len({(t[5],t[8],t[9],t[12],t[13]) for t in group})==1)
        if not eligible:
            result.extend(group)
            continue
        tiles=(group[0][8]+63)//64
        stripes=min(workers//len(group),tiles)
        width=64*((tiles+stripes-1)//stripes)
        for old in group:
            for stripe,col in enumerate(range(0,old[8],width)):
                t=old.copy()
                t[1]=old[1]+stripe*len(group)
                t[5]+=col*t[13]
                t[6]+=col*t[15]
                t[8]=min(width,old[8]-col)
                result.append(t)
    return result


def spread_vectors(replay):
    """Distribute independent Norm and RoPE work across the existing workers."""
    assert replay.workers == 16
    next_worker = defaultdict(int)
    moved = 0
    for task in replay.tasks:
        if task[2] != 0 or task[3] != 2 or task[16] not in (1, 2):
            continue
        # Carry the assignment across waves so both worker halves receive work.
        key = task[16], task[8], task[9]
        worker = next_worker[key] % replay.workers
        next_worker[key] += 1
        moved += int(worker != task[1])
        task[1] = worker
    replay.config.update(prefill_vector_spread=True, prefill_vector_moved_tasks=moved)


def tile_ffn_producers(replay, width):
    """Tile Gate, Up and SwiGLU in N while preserving full K and FP16 boundaries."""
    assert width in (256, 512, 1024)
    checks = sorted(replay.checks, key=lambda check: check[1].address)
    addresses = [tensor.address for _, tensor in checks]
    tensor_addresses = {name: tensor.address for name, tensor in checks}

    def output_name(task):
        return checks[bisect_right(addresses, task[6]) - 1][0]

    tasks = replay.tasks
    tiled = []
    index = 0
    while index < len(tasks):
        task = tasks[index]
        name = output_name(task)
        if task[2] != 0 or not name.endswith('.gate'):
            tiled.append(task)
            index += 1
            continue

        prefix = name[:-4]
        stages = {prefix + name: [] for name in ('gate', 'up', 'swiglu')}
        end = index
        while end < len(tasks):
            stage = stages.get(output_name(tasks[end]))
            if stage is None:
                break
            stage.append(tasks[end])
            end += 1
        gate, up, swiglu = stages.values()
        stripe_width = gate[0][8]
        prompt = replay.config['prompt']
        if (prompt % 64 or stripe_width % width or
                any(task[7] != 64 or task[8] != stripe_width for task in gate + up)):
            tiled.extend(tasks[index:end])
            index = end
            continue

        producer_count = (prompt // 64) * (8192 // stripe_width)
        assert len(gate) == len(up) == producer_count
        assert len(swiglu) == prompt
        gate_base, up_base, swi_base = (tensor_addresses[name] for name in stages)
        # Interleave N chunks across stripes before issuing same-worker SwiGLU.
        rows_per_request = min(64, 8192 // width)
        for offset in range(0, stripe_width, width):
            for original in gate + up:
                task = original.copy()
                task[5] += offset * task[13]
                task[6] += offset * task[15]
                task[8] = width
                tiled.append(task)
            for original in gate:
                row, col = divmod(original[6] - gate_base, original[14])
                col = col // 2 + offset
                for row_offset in range(0, 64, rows_per_request):
                    current_row = row + row_offset
                    task = swiglu[0].copy()
                    task[1], task[7], task[8] = original[1], rows_per_request, width
                    task[4] = gate_base + current_row * task[10] + col * task[11]
                    task[5] = up_base + current_row * task[12] + col * task[13]
                    task[6] = swi_base + current_row * task[14] + col * task[15]
                    tiled.append(task)
        index = end

    replay.tasks = tiled
    replay.config.update(ffn_producer_tile_n=width,
                         ffn_producer_owner='same worker as Gate/Up N stripe',
                         ffn_full_k_preserved=True)


def place_ffn_row_blocks(replay, block_rows=32):
    """Co-locate each FFN row block through its complete Down projection."""
    checks = sorted(replay.checks, key=lambda check: check[1].address)
    addresses = [tensor.address for _, tensor in checks]

    def output(task):
        return checks[bisect_right(addresses, task[6]) - 1]

    def copy_rows(task, tensor, row_start, row_end):
        row, _ = divmod(task[6] - tensor.address, tensor.rs)
        first = max(row_start, row)
        last = min(row_end, row + task[7])
        if first >= last:
            return None
        desc = task.copy()
        desc[7] = last - first
        desc[4] += (first - row) * task[10]
        desc[6] += (first - row) * task[14]
        if task[3] == 2:
            desc[5] += (first - row) * task[12]
        return desc

    tasks = replay.tasks
    placed = []
    readers = []
    index = 0
    while index < len(tasks):
        task = tasks[index]
        name, tensor = output(task)
        if task[2] or task[3] != 1 or not name.endswith('.gate'):
            placed.append(task)
            index += 1
            continue
        prefix = name.rsplit('.', 1)[0]
        ffn_names = {f'{prefix}.{stage}' for stage in ('gate', 'up', 'swiglu', 'down')}
        producers = defaultdict(list)
        down = defaultdict(list)
        while index < len(tasks):
            desc = tasks[index]
            stage, view = output(desc)
            if stage not in ffn_names:
                break
            row, column = divmod(desc[6] - view.address, view.rs)
            if stage.endswith('.down'):
                down[row].append((column, desc, view))
            else:
                # The tiled producer sequence already interleaves Gate/Up and SwiGLU.
                for chunk in range(row // block_rows, (row + desc[7] - 1) // block_rows + 1):
                    start = chunk * block_rows
                    producers[chunk].append(copy_rows(desc, view, start, start + block_rows))
            index += 1

        consumers = {}
        for row, stripes in sorted(down.items()):
            stripes.sort(key=lambda entry: entry[0])
            _, first, view = stripes[0]
            width = 0
            for column, desc, _ in stripes:
                if (column != width * first[15] or desc[4] != first[4]
                        or desc[5] != first[5] + width * first[13]
                        or desc[7] != first[7] or desc[9] != first[9] or desc[31]):
                    raise ValueError(f'Incompatible Down stripes for {prefix}, row {row}')
                width += desc[8]
            if width != view.cols or row % block_rows:
                raise ValueError(f'Incomplete Down row block for {prefix}, row {row}')
            for start in range(row, row + first[7], block_rows):
                desc = copy_rows(first, view, start, start + block_rows)
                desc[8] = width
                chunk = start // block_rows
                if chunk in consumers:
                    raise ValueError(f'Overlapping Down row blocks for {prefix}, row {start}')
                consumers[chunk] = desc
        if set(consumers) != set(producers) or len(consumers) != (tensor.rows + block_rows - 1) // block_rows:
            raise ValueError(f'Incomplete FFN producer/consumer blocks for {prefix}')
        for chunk, consumer in sorted(consumers.items()):
            worker = chunk % replay.workers
            for desc in producers[chunk]:
                desc[1] = worker
                placed.append(desc)
            consumer[1] = worker
            readers.append(len(placed))
            placed.append(consumer)

    if not readers:
        raise ValueError('No Prefill FFN row blocks found')
    replay.tasks = placed
    replay.ffn_row_readers = set(readers)
    replay.config.update(prefill_ffn_row_block_rows=block_rows,
                         ffn_producer_owner='same worker as Down row block')
