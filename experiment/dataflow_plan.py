"""Software dependencies and fixed-capacity LTCM residency. No new storage."""
from bisect import bisect_right
from collections import defaultdict
import struct
import os
import re

# Two disjoint unused regions in the existing 2 MiB worker GM. All original
# A/B/C buffers, score scratch and 16 DMA landing slots stay disjoint.
REGIONS=((0xb0000,0x110000),(0x120000,0x180000))

def memory_views(t):
    # (address, rows, cols, row stride, column stride, elem bytes)
    kind=t[3];a=(t[4],t[7],t[9] if kind==1 else t[8],t[10],t[11],4 if kind==4 else 2)
    reads=[];writes=[]
    if kind==1:
        reads=[a,(t[5],t[9],t[8],t[12],t[13],2)]
        writes=[(t[6],t[7],t[8],t[14],t[15],t[26])]
    elif kind==2:
        reads=[a,(t[5],t[7] if t[16] in (1,3,4,6) else 1,t[8],t[12],t[13],2)]
        writes=[(t[6],t[7],t[8],t[14],t[15],2)]
    elif kind==9:
        reads=[a,(t[5],t[7],t[8],t[12],t[13],2),(t[34],1,t[8],t[36],t[37],2)]
        writes=[(t[35],t[7],t[8],t[14],t[15],2),(t[6],t[7],t[8],t[14],t[15],2)]
    elif kind==3:reads=[a];writes=[(t[6],t[7],t[8],t[14],t[15],2)]
    elif kind==4:
        reads=[a];writes=[(t[6],t[7],t[8],t[14],t[15],2),(t[27],t[7],t[20],t[20]*2,2,2)]
    elif kind==5:
        reads=[(t[4],1,1,t[32] or 2,t[32] or 2,t[32] or 2)]
        # Embedding is immutable; runtime token selects its row.
        writes=[(t[6],1,t[8],t[14],t[15],2)]
    elif kind==6:
        reads=[a];writes=[(t[6],1,1,t[32] or 2,t[32] or 2,t[32] or 2)]
    elif kind==8:
        reads=[(t[4],t[16]+t[7],t[8],t[8]*2,2,2),(t[5],t[16]+t[7],t[8],t[8]*2,2,2)]
    return reads,writes

def extent(v):
    a,r,c,rs,cs,e=v
    return a,a+(r-1)*rs+(c-1)*cs+e

def rectangles_overlap(v,w,storage):
    """Exact byte rectangles in an allocated tensor's physical rows.

    Unsupported strided views conservatively overlap. Transposed views are
    normalized before checking, so ordinary N slices do not become false WAWs.
    """
    def rectangle(view):
        a,r,c,rs,cs,e=view
        if rs==e and cs!=e:r,c,rs,cs=c,r,cs,rs
        if cs!=e or (r!=1 and rs!=storage.rs):return None
        row,col=divmod(a-storage.address,storage.rs)
        if row<0 or col+c*e>storage.rs:return None
        return row,row+r,col,col+c*e
    a,b=rectangle(v),rectangle(w)
    if a is None or b is None:return True
    return a[0]<b[1] and b[0]<a[1] and a[2]<b[3] and b[2]<a[3]

def plan_resident_reuse(resident, tasks, regions, output_consumers, repack=True):
    """Place the same resident outputs with earlier lifetimes and 4 KiB alignment.

    The runtime gates each reservation on completion credits from prior
    occupants. Task order here proves that every such credit can arrive
    before its successor is needed, even when TE and SFU retire out of order.
    """
    ordered = sorted(resident.items())
    readers = [sorted(output_consumers(task, view)) for (task, _), (_, _, view) in ordered]
    live = defaultdict(list)
    original = [(key, entry, (entry[2][1] * entry[2][2] * entry[2][5] + 63) // 64 * 64)
                for key, entry in ordered]
    placed = [] if repack else original
    for ((task, slot), (_, _, view)), users in zip(ordered if repack else (), readers):
        worker = tasks[task][1]
        active = [item for item in live[worker] if item[0] >= task]
        live[worker] = active
        size = view[1] * view[2] * view[5]
        alignment = 4096 if size >= 4096 else 64
        span = (size + alignment - 1) // alignment * alignment
        start = None
        for lo, hi in regions:
            cursor = lo
            for _, begin, end in sorted(active, key=lambda item: item[1]):
                if end <= lo or begin >= hi:
                    continue
                candidate = (cursor + alignment - 1) // alignment * alignment
                if candidate + span <= begin:
                    break
                cursor = max(cursor, end)
            candidate = (cursor + alignment - 1) // alignment * alignment
            if candidate + span <= hi:
                start = candidate
                break
        if start is None:
            # Preserve baseline resident admission on shapes with tight packing.
            placed = original
            break
        active.append((max(users), start, start + span))
        placed.append(((task, slot), (start, max(users), view), span))

    # At 64-byte granularity, collect the most recent owner of every span.
    # Same-task outputs can be reserved together and may not overlap.
    owners = defaultdict(dict)
    prerequisites = []
    for index, (((task, _), (start, _, _), span), users) in enumerate(zip(placed, readers)):
        cells = range(start // 64, (start + span) // 64)
        previous = owners[tasks[task][1]]
        deps = sorted({previous[cell] for cell in cells if cell in previous})
        if any(placed[p][0][0] >= task or max(readers[p]) >= task for p in deps):
            raise ValueError('Resident reuse must follow the previous producer and all its readers')
        prerequisites.append(deps)
        for cell in cells:
            previous[cell] = index
    return placed, readers, prerequisites

def write_ffn_fusion_groups(path, tasks, resident, readers, checks, tensor):
    """Describe pairs of whole local Gate/Up outputs with the same SwiGLU readers."""
    candidates = defaultdict(dict)
    for key, (_, _, view) in resident.items():
        producer, _ = key
        task = tasks[producer]
        if task[2] != 0 or task[3] != 1 or task[16] != 0:
            continue
        name = checks[tensor(view)][0]
        layer, _, role = name.rpartition('.')
        if role not in ('gate', 'up'):
            continue
        users = tuple(readers[key])
        if not all(tasks[user][3] == 2 and tasks[user][16] == 6 for user in users):
            continue
        pair = candidates[(layer, task[1], users)]
        if role in pair:
            pair[role] = None
        else:
            pair[role] = producer
    groups = sorted((min(pair.values()), max(pair.values()), users)
                    for (_, _, users), pair in candidates.items()
                    if len(pair) == 2 and None not in pair.values())
    with (path / 'ltcm_ffn_groups.bin').open('wb') as stream:
        stream.write(struct.pack('<2Q', 1, len(groups)))
        for first, second, users in groups:
            stream.write(struct.pack(f'<{len(users)+3}Q', first, second, len(users), *users))
    return len(groups)

def write_swiglu_groups(path, tasks, resident, readers, checks, tensor):
    """Describe adjacent page-aligned SwiGLU outputs with one local Down reader."""
    candidates = defaultdict(list)
    for key, (_, _, view) in resident.items():
        producer, _ = key
        worker, phase, kind = tasks[producer][1:4]
        users = readers[key]
        address, rows, cols, rs, cs, elem = view
        if (phase or kind != 2 or tasks[producer][16] != 6 or len(users) != 1
                or rows * cols * elem % 4096):
            continue
        reader = tasks[users[0]]
        name, storage = checks[tensor(view)]
        if (tuple(reader[1:4]) != (worker, 0, 1) or reader[16] != 0
                or tensor(memory_views(reader)[0][0]) != tensor(view)
                or not re.fullmatch(r'prefill\.l\d+\.swiglu', name)):
            continue
        row, col = divmod(address - storage.address, rs)
        if col + cols * elem <= rs:
            candidates[(worker, users[0], storage.address, row, rows, rs, cs, elem)].append(
                (col, col + cols * elem, producer))

    groups = []
    for (_, reader, *_), members in candidates.items():
        group = []
        end = None
        for first, last, producer in sorted(members):
            if len(group) == 4 or first != end:
                if len(group) > 1:
                    groups.append((reader, group))
                group = []
            group.append(producer)
            end = last
        if len(group) > 1:
            groups.append((reader, group))
    with (path / 'ltcm_swiglu_groups.bin').open('wb') as stream:
        stream.write(struct.pack('<2Q', 1, len(groups)))
        for reader, producers in sorted(groups):
            stream.write(struct.pack(f'<{len(producers) + 2}Q', reader, len(producers), *producers))
    return len(groups)


def write_resident_groups(path, tasks, resident, readers, checks, tensor, share_residual_entries=False):
    """Share entries for adjacent views with matching local readers or residual reader roles."""
    candidates = defaultdict(dict)
    outputs = defaultdict(int)
    for producer, _ in resident:
        outputs[producer] += 1
    for key, (_, _, view) in resident.items():
        producer, _ = key
        worker, phase = tasks[producer][1:3]
        address, rows, cols, rs, cs, elem = view
        users = tuple(readers[key])
        if phase or outputs[producer] != 1 or rows * cols * elem % 4096 or cs != elem:
            continue
        if any(tasks[user][2] or tasks[user][1] != worker for user in users):
            continue
        name, storage = checks[tensor(view)]
        if rs != storage.rs:
            continue
        row, col = divmod(address - storage.address, rs)
        if col + cols * elem <= rs:
            if share_residual_entries and len(users) > 1 and (tasks[producer][3], tasks[producer][16]) == (2, 3):
                reader_key = ('roles', tuple((tasks[user][3], tasks[user][16]) for user in users))
            else:
                reader_key = ('tasks', users)
            candidates[(worker, reader_key, name, rs, elem)][(row, col)] = (
                producer, rows, cols, users[0])

    groups = []
    for (_, _, _, _, elem), views in candidates.items():
        for horizontal in (True, False):
            for row, col in sorted(views):
                if (row, col) not in views:
                    continue
                producer, rows, cols, first_reader = views[row, col]
                group = [producer]
                positions = [(row, col)]
                for _ in range(3):
                    row, col = (row, col + cols * elem) if horizontal else (row + rows, col)
                    neighbor = views.get((row, col))
                    if neighbor is None or neighbor[1:3] != (rows, cols):
                        break
                    earliest_reader = min(first_reader, neighbor[3])
                    if max(*group, neighbor[0]) >= earliest_reader:
                        break
                    group.append(neighbor[0])
                    first_reader = earliest_reader
                    positions.append((row, col))
                if len(group) > 1:
                    groups.append((first_reader, group))
                    for position in positions:
                        del views[position]

    with (path / 'ltcm_resident_groups.bin').open('wb') as stream:
        stream.write(struct.pack('<2Q', 2 if share_residual_entries else 1, len(groups)))
        for first_reader, producers in sorted(groups):
            stream.write(struct.pack(f'<{len(producers) + 2}Q', first_reader, len(producers), *producers))
    return len(groups)


def write_required_residency(path, tasks, resident, readers, dependencies, windowed=False,
                             target_readers=None):
    """Reserve space for complete same-worker GEMM inputs with one reader."""
    candidates = defaultdict(list)
    for (producer, slot), (_, _, view) in resident.items():
        users = readers[producer, slot]
        if slot == 0 and len(users) == 1 and not tasks[producer][2] and tasks[producer][3] in (2, 3):
            candidates[users[0]].append((producer, view))

    chains = defaultdict(list)
    for reader, members in candidates.items():
        if target_readers is not None and reader not in target_readers:
            continue
        task = tasks[reader]
        if task[2] or task[3] != 1 or task[16] or task[31]:
            continue
        (base, rows, cols, stride, column_stride, elem) = memory_views(task)[0][0]
        size = rows * cols * elem
        limit = 2 * 1024 * 1024 if windowed else 1024 * 1024
        if column_stride != elem or not size or size > limit:
            continue
        row_spans = [[] for _ in range(rows)]
        producers = []
        for producer, (address, height, width, rs, cs, e) in members:
            row, col = divmod(address - base, stride)
            if rs != stride or cs != elem or e != elem or row < 0 or row + height > rows:
                continue
            end = col + width * elem
            if end > cols * elem:
                continue
            producers.append(producer)
            for index in range(row, row + height):
                row_spans[index].append((col, end))

        def covers_row(spans):
            end = 0
            for start, next_end in sorted(spans):
                if start != end:
                    return False
                end = next_end
            return end == cols * elem

        if all(covers_row(spans) for spans in row_spans):
            chains[task[1]].append((min(producers), reader, size, sorted(producers)))

    selected = []
    for worker, groups in sorted(chains.items()):
        previous = -1
        for first, reader, size, producers in sorted(groups):
            if first <= previous:
                continue
            if previous >= 0:
                for producer in producers:
                    dependencies[producer] = sorted(set(dependencies[producer]) | {previous})
            selected.append((worker, reader, size, producers))
            previous = reader
    if target_readers is not None and {reader for _, reader, _, _ in selected} != target_readers:
        raise ValueError('The FFN row plan must cover every Down reader with a complete local input')
    with (path / 'ltcm_required_residency.bin').open('wb') as stream:
        stream.write(struct.pack('<2Q', 1, len(selected)))
        for worker, reader, size, producers in selected:
            stream.write(struct.pack(f'<{len(producers) + 4}Q', worker, reader, size, len(producers), *producers))
    return len(selected)


def write_peer_activations(path, tasks, views, tensor, consumers, same_worker=False):
    """Find GEMM inputs fully covered by the hardware's tiled SFU handoff."""
    stripes = defaultdict(list)
    pieces = defaultdict(list)
    for index, (task, (reads, writes)) in enumerate(zip(tasks, views, strict=True)):
        if task[2] or len(writes) != 1:
            continue
        if task[3] == 1 and not task[16] and not task[31]:
            activation = reads[0]
            _, rows, cols, stride, step, elem = activation
            if (rows, cols, step, elem) == (64, 8192, 2, 2) and stride >= cols * elem:
                stripes[activation].append(index)
        elif task[3] == 2 and task[16] == 6:
            output = writes[0]
            if (output[1], output[2], output[4], output[5]) == (16, 512, 2, 2):
                pieces[tensor(output)].append((index, output))
    groups = []
    for view, readers in stripes.items():
        if len(readers) != 2 and not (same_worker and len(readers) == 1):
            continue
        workers = {tasks[reader][1] for reader in readers}
        base, rows, cols, stride, step, elem = view
        if len(workers) != len(readers):
            continue
        reader_set = set(readers)
        covered = set()
        members = []
        for index, (address, height, width, rs, cs, size) in pieces[tensor(view)]:
            row, col = divmod(address - base, stride)
            if row < 0 or row + height > rows or col + width * elem > cols * elem:
                continue
            if (index >= readers[0] or consumers[index] != reader_set or tasks[index][1] not in workers
                    or (rs, cs, size) != (stride, step, elem)
                    or row % 16 or col % (width * elem)):
                break
            if (row, col) in covered:
                raise ValueError('Overlapping peer activation pieces')
            covered.add((row, col))
            members.append(index)
        else:
            if len(covered) * 16 * 512 == rows * cols:
                groups.append((readers, members))
    with (path / 'ltcm_peer_activations.bin').open('wb') as stream:
        stream.write(struct.pack('<2Q', 2 if same_worker else 1, len(groups)))
        for readers, members in groups:
            fields = [*readers, len(members), *members]
            if same_worker:
                fields.insert(0, len(readers))
            stream.write(struct.pack(f'<{len(fields)}Q', *fields))
    return groups


def write_prefill_exchanges(path, tasks, views, checks, tensor, output_consumers, packed_producers):
    """Describe one packed replica per destination for each eligible output."""
    records = []
    for producer, (_, outputs) in enumerate(views):
        if producer in packed_producers or tasks[producer][2] or len(outputs) != 1:
            continue
        view, = outputs
        address, rows, cols, stride, step, elem = view
        key = tensor(view)
        name, storage = checks[key]
        readers = output_consumers(producer, view)
        data_readers = {reader for reader in readers if tasks[reader][3] != 8}
        persistent = bool(re.fullmatch(r'l\d+\.h\d+\.[KV]', name))
        if (rows * cols * elem > 256 * 1024 or step != elem or stride != storage.rs
                or not data_readers or all(tasks[reader][1] == tasks[producer][1] for reader in data_readers)):
            continue
        by_worker = defaultdict(list)
        for reader in sorted(data_readers):
            by_worker[tasks[reader][1]].append(reader)
        destinations = []
        for worker, users in sorted(by_worker.items()):
            row0, row1, col0, col1 = rows, 0, cols, 0
            base_row, base_column = divmod(address - storage.address, stride)
            for reader in users:
                for access in views[reader][0]:
                    if tensor(access) != key or not rectangles_overlap(access, view, storage):
                        continue
                    start, height, width, rs, cs, size = access
                    if rs == size and cs != size:
                        height, width, rs, cs = width, height, cs, rs
                    if cs != elem or size != elem or (height != 1 and rs != stride):
                        break
                    row, col = divmod(start - storage.address, stride)
                    lo, hi = max(0, row - base_row), min(rows, row - base_row + height)
                    first, last = (col - base_column) // elem, (col - base_column) // elem + width
                    row0, row1 = min(row0, lo), max(row1, hi)
                    col0, col1 = min(col0, max(0, first)), max(col1, min(cols, last))
                else:
                    continue
                break
            else:
                if row0 < row1 and col0 < col1:
                    destinations.append((worker, row0, row1, col0, col1, users))
                    continue
            break
        if len(destinations) == len(by_worker):
            records.append((producer, view, persistent, destinations))
    with (path / 'ltcm_prefill_exchanges.bin').open('wb') as stream:
        stream.write(struct.pack('<2Q', 1, len(records)))
        for producer, view, persistent, destinations in records:
            stream.write(struct.pack('<9Q', producer, *view, persistent, len(destinations)))
            for worker, row0, row1, col0, col1, users in destinations:
                fields = [worker, row0, row1, col0, col1, len(users), *users]
                stream.write(struct.pack(f'<{len(fields)}Q', *fields))
    return len(records)


def write_projection_groups(path, tasks, resident, readers, checks, tensor):
    """Group complete same-worker RMSNorm inputs of the next layer's Q/K/V."""
    candidates = defaultdict(list)
    positions = {}
    worker_tasks = defaultdict(list)
    for task_id, task in enumerate(tasks):
        local = worker_tasks[task[1]]
        positions[task_id] = len(local)
        local.append(task_id)
    for key, (_, _, view) in resident.items():
        producer, _ = key
        if not re.fullmatch(r'prefill\.l[1-9]\d*\.rms1', checks[tensor(view)][0]):
            continue
        users = tuple(readers[key])
        if len(users) != 3 or any(tuple(tasks[user][1:4]) != (tasks[producer][1], 0, 1)
                                  for user in users):
            continue
        inputs = [memory_views(tasks[user])[0][0] for user in users]
        roles = {checks[tensor(memory_views(tasks[user])[1][0])][0].rsplit('.', 1)[-1]
                 for user in users}
        if len(set(inputs)) == 1 and roles == {'q', 'k', 'v'}:
            candidates[users].append((producer, view))
    groups = []
    for users, members in candidates.items():
        source, rows, cols, stride, column_stride, elem = memory_views(tasks[users[0]])[0][0]
        cursor = source
        if len(members) > 64:
            continue
        for _, (address, row_count, *layout) in sorted(members, key=lambda member: member[1][0]):
            if address != cursor or layout != [cols, stride, column_stride, elem]:
                break
            cursor += row_count * stride
        else:
            if cursor == source + rows * stride:
                producers = sorted(producer for producer, _ in members)
                local = worker_tasks[tasks[producers[0]][1]]
                # The shared workspace lives through all three projections.
                if local[positions[producers[0]]:positions[users[-1]] + 1] == [*producers, *users]:
                    groups.append((producers, users))
    with (path / 'ltcm_projection_groups.bin').open('wb') as stream:
        stream.write(struct.pack('<2Q', 1, len(groups)))
        for producers, users in sorted(groups):
            stream.write(struct.pack(f'<{len(producers)+4}Q', len(producers), *producers, *users))
    return len(groups)

def write_attention_continuations(path, tasks, resident, readers, checks, tensor):
    """Mark complete online outputs read as state by the next same-query KV tile."""
    pairs = []
    for key, (_, _, view) in resident.items():
        producer, _ = key
        task = tasks[producer]
        users = readers[key]
        if (task[2], task[3], task[16]) != (0, 2, 3) or len(users) != 1:
            continue
        name = checks[tensor(view)][0]
        match = re.fullmatch(r'(prefill\.l\d+\.head\d+\.q\d+)\.k(\d+)\.out', name)
        if not match:
            continue
        consumer = users[0]
        reader = tasks[consumer]
        inputs, outputs = memory_views(reader)
        if ((reader[1], reader[2], reader[3], reader[16]) != (task[1], 0, 2, 4)
                or inputs[0] != view):
            continue
        next_name = checks[tensor(outputs[0])][0]
        if next_name == f'{match[1]}.k{int(match[2])+1}.old':
            pairs.append((producer, consumer))
    with (path / 'ltcm_attention_continuations.bin').open('wb') as stream:
        stream.write(struct.pack('<2Q', 1, len(pairs)))
        for pair in pairs:
            stream.write(struct.pack('<2Q', *pair))
    return len(pairs)


def write_gemm_input_tiles(path, tasks, views, dependencies, tensor, checks, peer_groups,
                           stream_norm=False):
    """List the A producers for each K tile and the task-wide launch barriers."""
    peer_readers = {reader for readers, _ in peer_groups if len(readers) == 2 for reader in readers}
    planned = []
    norm_writers = set()
    for reader, task in enumerate(tasks):
        if task[2] or task[3] != 1 or task[16] or task[31] or reader in peer_readers:
            continue
        activation, weight = views[reader][0]
        base, rows, cols, row_stride, col_stride, elem = activation
        if elem != 2 or col_stride != 2:
            continue
        tensor_id = tensor(activation)
        storage = checks[tensor_id][1]
        producers = {}
        for writer in dependencies[reader]:
            overlaps = [view for view in views[writer][1]
                        if tensor(view) == tensor_id and rectangles_overlap(activation, view, storage)]
            if overlaps:
                producers[writer] = overlaps
        if not producers:
            continue
        barriers = set(dependencies[reader]) - producers.keys()
        for writer, outputs in producers.items():
            producer = tasks[writer]
            if (stream_norm and producer[3] == 2 and producer[16] == 2
                    and producer[8] == cols == 2048 and producer[15] == 2
                    and all((output[0] - base) % row_stride == 0 for output in outputs)):
                norm_writers.add(writer)
            # A copy on this worker needs both execution lanes. Vector producers
            # can run on the SFU lane while the GEMM occupies the TU lane.
            if (producer[3] not in (2, 3)
                    or (producer[1] == task[1] and producer[3] != 2)
                    or any(tensor(output) == tensor(weight) for output in outputs)):
                barriers.add(writer)
            else:
                barriers.update(set(dependencies[writer]) - producers.keys())
        tiles = []
        for col in range(0, cols, 64):
            view = (base + col * elem, rows, min(64, cols - col), row_stride, col_stride, elem)
            tiles.append([writer for writer, outputs in producers.items()
                          if any(rectangles_overlap(view, output, storage) for output in outputs)])
        planned.append((reader, sorted(barriers), tiles))
    with (path / 'ltcm_gemm_input_tiles.bin').open('wb') as stream:
        stream.write(struct.pack('<2Q', 2 if stream_norm else 1, len(planned)))
        for reader, barriers, tiles in planned:
            stream.write(struct.pack('<3Q', reader, len(barriers), len(tiles)))
            stream.write(struct.pack(f'<{len(barriers)}Q', *barriers))
            for writers in tiles:
                stream.write(struct.pack(f'<{len(writers) + 1}Q', len(writers), *writers))
        if stream_norm:
            stream.write(struct.pack(f'<{len(norm_writers) + 1}Q', len(norm_writers), *sorted(norm_writers)))
    return len(planned)


def plan(program,path):
    program.config['attention_residency']=os.environ.get('HYBRID_ATTENTION_RESIDENCY')=='1'
    program.config['attention_softmax_lookahead']=os.environ.get('HYBRID_ATTENTION_SOFTMAX_LOOKAHEAD')=='1'
    program.config['attention_task_completion']=os.environ.get('HYBRID_ATTENTION_TASK_COMPLETION')=='1'
    program.config['attention_direct_score']=os.environ.get('HYBRID_ATTENTION_DIRECT_SCORE')=='1'
    program.config['attention_packed_local']=os.environ.get('HYBRID_ATTENTION_PACKED_LOCAL')=='1'
    kv_cache=os.environ.get('HYBRID_ATTENTION_KV_CACHE')=='1'
    program.config['attention_kv_cache']=kv_cache
    program.config['attention_q_reuse']=kv_cache and os.environ.get('HYBRID_ATTENTION_Q_REUSE')=='1'
    program.config['attention_kv_prefetch']=kv_cache and os.environ.get('HYBRID_ATTENTION_KV_PREFETCH')=='1'
    regions=((0xb0000,0x110000),(0x120000,0x160000)) if kv_cache else REGIONS
    deep=os.environ.get('HYBRID_ATTENTION_DEEP')=='1'
    program.config['attention_deep']=deep
    concurrent=deep or os.environ.get('HYBRID_ATTENTION_CONCURRENT')=='1'
    program.config['attention_concurrent']=concurrent
    ffn_pipeline=os.environ.get('GOLEM_FFN_PRODUCER_PIPELINE')=='1'
    tasks=program.tasks;views=[memory_views(t) for t in tasks]
    checks=sorted(program.checks,key=lambda x:x[1].address)
    bases=[t.address for _,t in checks]
    def tensor(v):return bisect_right(bases,v[0])-1
    exact=program.config.get('exact_dependencies',False)
    def overlap(v,old,key):
        return not exact or rectangles_overlap(v,old,checks[key][1])
    # Coarse row intervals, with exact output/input rectangle bounding boxes.
    # Dependencies are conservative; only actual producers create RAW edges.
    writers=defaultdict(list);readers=defaultdict(list);dependencies=[]
    consumer_workers=defaultdict(set);consumers=defaultdict(set);last_use={};producer_by_task={}
    lane_last={}
    for i,(t,(rr,ww)) in enumerate(zip(tasks,views)):
        deps=set()
        if t[3]==7:dependencies.append([]);continue
        # Only Prefill QK and online Softmax may overlap. Other operations
        # drain both lanes. Softmax order preserves online job state updates.
        eligible=concurrent and t[2]==0 and (t[3]==4 or (t[3]==1 and (t[16]==1 or (deep and t[16]==2) or (ffn_pipeline and t[16]==0))) or (deep and t[3]==2))
        lanes=('sfu',) if eligible and t[3] in (2,4) else ('te',) if eligible else ('te','sfu')
        for lane in lanes:
            if (t[1],lane) in lane_last:deps.add(lane_last[t[1],lane])
            lane_last[t[1],lane]=i
        for v in rr:
            lo,hi=extent(v);key=tensor(v)
            for a,b,j,old in writers[key]:
                if lo<b and a<hi and overlap(v,old,key):
                    deps.add(j);consumer_workers[j].add(t[1]);consumers[j].add(i);last_use[j]=i
            readers[key].append((lo,hi,i,v))
        for v in ww:
            lo,hi=extent(v);key=tensor(v)
            for a,b,j,old in writers[key]+readers[key]:
                if lo<b and a<hi and overlap(v,old,key):deps.add(j)
            writers[key].append((lo,hi,i,v))
            producer_by_task[i]=v
        dependencies.append(sorted(deps-{i}))
    if concurrent:
        # Keep a QK score slot until the next full-lane operation, permitting
        # the following QK to use a distinct existing slot while SFU reads it.
        for i,t in enumerate(tasks):
            if t[2]==0 and t[3]==1 and t[16]==1 and i in last_use:
                barrier=next((j for j in range(i+1,len(tasks)) if tasks[j][1]==t[1]
                              and not (tasks[j][3]==4 or (tasks[j][3]==1 and tasks[j][16]==1))),None)
                if barrier is not None:last_use[i]=max(last_use[i],barrier)
    def output_consumers(i,v):
        lo,hi=extent(v);key=tensor(v)
        return {j for j in consumers[i] if any(lo<extent(r)[1] and extent(r)[0]<hi
                and tensor(r)==key and overlap(r,v,key) for r in views[j][0])}
    # Allocate pinned producer outputs only when every future reader is on
    # that same worker. Slots cannot be reused before the final consumer task
    # has retired (per-worker task order is an explicit dependency above).
    rotate_ffn=ffn_pipeline and os.environ.get('GOLEM_FFN_ROTATE_RESIDENT')=='1'
    dynamic = program.config.get('ltcm_segments', 0) > 0
    dynamic_readers = {}
    resident_cursor={}
    free={w:list(regions) for w in range(program.workers)};live=defaultdict(list);resident={}
    def release(w,i):
        keep=[]
        for end,a,b in live[w]:
            if end<i:free[w].append((a,b))
            else:keep.append((end,a,b))
        live[w]=keep;free[w].sort();merged=[]
        for a,b in free[w]:
            if merged and merged[-1][1]==a:merged[-1]=(merged[-1][0],b)
            else:merged.append((a,b))
        free[w]=merged
    for i,t in enumerate(tasks):
        w=t[1];release(w,i)
        rr,ww=views[i]
        multi=os.environ.get('HYBRID_ATTENTION_RESIDENCY')=='1' and t[3]==4
        if (len(ww)!=1 and not multi) or t[3] in (5,6,8) or consumer_workers[i]!={w}:continue
        for output_index,v in enumerate(ww):
            a,r,c,rs,cs,e=v
            # Producer outputs are packed when stored locally. Admission does not
            # allow arbitrary address aliasing or cross-worker zero-cost sharing.
            if cs!=e:continue
            # KV is shared persistent HBM state, never an elided private output.
            if any(lo<rec[key]+rec['capacity']*rec['dim']*2 and rec[key]<hi
                   for rec in program.cache_records for key in ('k_address','v_address')
                   for lo,hi in [extent(v)]):continue
            size=(r*c*e+63)//64*64
            users=output_consumers(i,v)
            if not users:continue
            if dynamic:
                resident[(i,output_index)] = (0, max(users), v)
                dynamic_readers[(i,output_index)] = sorted(users)
                continue
            end=max(users)
            if concurrent and t[2]==0 and t[3]==1 and t[16]==1:end=max(end,last_use[i])
            rotating=rotate_ffn and t[2]==0 and t[3]==1 and t[16]==0 and t[7]==64 and t[9]==2048 and t[14]==16384 and t[8]==512
            choices=[(j,lo,hi) for j,(lo,hi) in enumerate(free[w]) if hi-lo>=size]
            if rotating:
                cursor=resident_cursor.get(w,regions[0][0])
                ahead=[(j,max(lo,cursor),hi) for j,lo,hi in choices if hi-max(lo,cursor)>=size]
                choices=sorted(ahead,key=lambda x:x[1]) if ahead else choices
            for j,lo,hi in choices:
                resident[(i,output_index)]=(lo,end,v)
                original_lo=free[w][j][0]
                fragments=[(original_lo,lo)] if original_lo<lo else []
                free[w][j:j+1]=fragments+[(lo+size,hi)]
                live[w].append((end,lo,lo+size))
                if rotating:resident_cursor[w]=lo+size
                break
    online_reuse = os.environ.get('GOLEM_LTCM_ONLINE_REUSE') == '1'
    if os.environ.get('HYBRID_DISABLE_RESIDENCY')=='1':
        if online_reuse:
            raise ValueError('Online LTCM reuse requires resident dataflow')
    if concurrent and not online_reuse and not dynamic:
        # Task indices are topological labels, not completion order across
        # TE/SFU lanes. The release fence must follow every reader, including
        # PV when a later-index scale operation can otherwise finish first.
        # P and scale have separate reader sets, so their lifetimes do not
        # force the independent SFU scale computation to wait for PV.
        for (producer,_),(_,end,v) in resident.items():
            dependencies[end]=sorted(set(dependencies[end])|(output_consumers(producer,v)-{end}))
        allocations=sorted((i,local,local+v[1]*v[2]*v[5],last,tasks[i][1])
                           for (i,_),(local,last,v) in resident.items())
        for j,(i,a,b,last,w) in enumerate(allocations):
            for old,c,d,end,ww in allocations[:j]:
                if old<i and ww==w and a<d and c<b:
                    dependencies[i]=sorted(set(dependencies[i])|{end})
    if os.environ.get('HYBRID_DISABLE_RESIDENCY')=='1':resident={}
    reuse_stats = {}
    if online_reuse:
        repack = os.environ.get('HYBRID_LTCM_REUSE_LAYOUT') != 'original'
        placed, reader_lists, reuse_edges = plan_resident_reuse(resident, tasks, regions, output_consumers, repack)
        reuse_stats = dict(online_reuse=True,
                           relocated_outputs=sum(entry[0] != resident[key][0] for key, entry, _ in placed),
                           reuse_edges=sum(map(len, reuse_edges)))
        resident = {key: entry for key, entry, _ in placed}
        with (path/'resident_reuse.bin').open('wb') as f:
            f.write(struct.pack('<Q', len(placed)))
            for (_, _, span), readers, prior in zip(placed, reader_lists, reuse_edges):
                fields = [span, len(readers), len(prior), *readers, *prior]
                f.write(struct.pack(f'<{len(fields)}Q', *fields))
    if dynamic:
        with (path/'ltcm_objects.bin').open('wb') as f:
            f.write(struct.pack('<2Q', 1, len(resident)))
            for key in resident:
                users = dynamic_readers[key]
                f.write(struct.pack(f'<{len(users) + 1}Q', len(users), *users))
    fusion_groups = {}
    if dynamic:
        fusion_groups['ltcm_attention_continuations'] = write_attention_continuations(
            path, tasks, resident, dynamic_readers, checks, tensor)
    if dynamic and program.config.get('ltcm_ffn_admission', 'off') != 'off':
        fusion_groups['ltcm_ffn_groups'] = write_ffn_fusion_groups(
            path, tasks, resident, dynamic_readers, checks, tensor)
    if dynamic and program.config.get('ltcm_projection_groups', False):
        fusion_groups['ltcm_projection_groups'] = write_projection_groups(
            path, tasks, resident, dynamic_readers, checks, tensor)
    if dynamic and program.config.get('ltcm_swiglu_groups', False):
        fusion_groups['ltcm_swiglu_groups'] = write_swiglu_groups(
            path, tasks, resident, dynamic_readers, checks, tensor)
    if dynamic and program.config.get('ltcm_prefill_residency', False):
        fusion_groups['ltcm_resident_groups'] = write_resident_groups(
            path, tasks, resident, dynamic_readers, checks, tensor,
            share_residual_entries=program.config.get('ltcm_share_residual_entries', False))
    if dynamic and (program.config.get('ltcm_required_residency', False)
                    or program.config.get('ltcm_window_residency', False)):
        fusion_groups['ltcm_required_residency'] = write_required_residency(
            path, tasks, resident, dynamic_readers, dependencies,
            windowed=program.config.get('ltcm_window_residency', False),
            target_readers=getattr(program, 'ffn_row_readers', None))
    peer_groups = []
    if dynamic and program.config.get('ltcm_peer_activations'):
        peer_groups = write_peer_activations(path, tasks, views, tensor, consumers,
                                             same_worker=program.config.get('ltcm_prefill_producer_a', False))
        fusion_groups['ltcm_peer_activations'] = len(peer_groups)
    if dynamic and program.config.get('ltcm_prefill_exchanges'):
        fusion_groups['ltcm_prefill_exchanges'] = write_prefill_exchanges(
            path, tasks, views, checks, tensor, output_consumers,
            {producer for _, members in peer_groups for producer in members})
    if dynamic and program.config.get('ltcm_prefill_tile_stream'):
        fusion_groups['ltcm_gemm_input_tiles'] = write_gemm_input_tiles(
            path, tasks, views, dependencies, tensor, checks, peer_groups,
            stream_norm=program.config.get('ltcm_prefill_norm_tiles', False))
    with (path/'schedule.bin').open('wb') as f:
        f.write(struct.pack('<Q',len(tasks)))
        for deps in dependencies:
            f.write(struct.pack('<Q',len(deps)))
            if deps:f.write(struct.pack('<'+'Q'*len(deps),*deps))
    with (path/'residency.bin').open('wb') as f:
        f.write(struct.pack('<Q',len(resident)))
        for (i,_),(local,last,v) in resident.items():f.write(struct.pack('<9Q',i,local,last,*v))
    return dict(dependency_edges=sum(map(len,dependencies)),resident_outputs=len(resident),
                dependency_precision='aligned byte rectangles with conservative strided fallback' if exact else 'conservative extent bounding boxes',
                reserved_ltcm_regions=() if dynamic else regions,reserved_bytes=0 if dynamic else sum(b-a for a,b in regions),
                attention_kv_cache_region=(0x160000,0x180000) if kv_cache else None,
                residency=('Logical output candidates with runtime placement' if dynamic else
                           'Pinned single-worker producer-consumer intervals; no HBM write/read for admitted outputs'),
                scheduling='Task dependency DAG with per-worker order, global barrier only for phase switch',
                resident_tasks=sorted({i for i,_ in resident}), **reuse_stats, **fusion_groups)

def fuse_add_norm(program):
    """One SFU Add then RMSNorm descriptor, preserving rounded Add output."""
    by_wave=defaultdict(list)
    for i,t in enumerate(program.tasks):by_wave[t[0]].append((i,t))
    remove=set();count=0
    for wave in sorted(by_wave):
        before={t[1]:(i,t) for i,t in by_wave[wave] if t[3]==2 and t[16]==3}
        for j,n in by_wave.get(wave+1,[]):
            if n[3]!=2 or n[16]!=2 or n[1] not in before:continue
            i,a=before[n[1]]
            if a[6]!=n[4] or a[7:9]!=n[7:9] or a[14:16]!=n[10:12]:continue
            a[3]=9;a[34]=n[5];a[35]=a[6];a[6]=n[6];a[36]=n[12];a[37]=n[13]
            remove.add(j);count+=1
    program.tasks=[t for i,t in enumerate(program.tasks) if i not in remove]
    return count
