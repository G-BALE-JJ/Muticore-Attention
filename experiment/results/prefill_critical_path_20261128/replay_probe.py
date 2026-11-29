"""Replay the frozen S512 program with one diagnostic resource group accelerated."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

campaign = Path(__file__).resolve().parent
root = campaign.parents[2]
original = root / 'experiment' / 'real_config.py'

if os.environ.get('PREFILL_CRITICAL_SST_CONFIG') == '1':
    settings = (Path(os.environ['HYBRID_PROGRAM']).parent / 'probe.json')
    settings = json.loads(settings.read_text())
    config = original.read_text()
    parameter = "'local_access_bytes_per_cycle':256"
    assert config.count(parameter) == 1
    config = config.replace(parameter, f"'local_access_bytes_per_cycle':{settings['local_bytes_per_cycle']}")
    parameter = "'clock':'1.25GHz'"
    assert config.count(parameter) == 1
    config = config.replace(parameter, f"'clock':'{settings['hbm_clock']}'")
    if settings.get('tu_feed_bytes_per_cycle', 256) != 256:
        anchor = "    t=c.setSubComponent('tile_engine','golem.TileEngineLocal',w)"
        assert config.count(anchor) == 1
        rate = settings['tu_feed_bytes_per_cycle']
        config = config.replace(anchor,
            f"    a.addParams({{'matrixBroadcastBytesPerCycle':{rate},'inputScatterBytesPerCycle':{rate}}})\n{anchor}")
    globals()['__file__'] = str(original)
    exec(compile(config, str(original), 'exec'))
else:
    sys.path.insert(0, str(root / 'experiment'))
    from architecture import NETWORK_BANDWIDTH, PREFILL_ENVIRONMENT
    from metrics import summarize_tu_utilization
    from run import collect_hbm, prepare_hbm, validate

    variant = sys.argv[1]
    out = campaign / variant
    assert variant in {'s512-local2x', 's512-external2x', 's512-noc2x', 's512-tu-feed2x', 's512-replay'}
    base = campaign.parent / 'ltcm_dma_landing_reuse_20261128' / 's512-reuse'
    prov = json.loads((base / 'provenance.json').read_text())
    def sha256(path):
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1 << 20), b''):
                digest.update(block)
        return digest.hexdigest()

    for name, digest in prov['sha256'].items():
        path = root / name
        if path.suffix == '.so' or path.name in {'architecture.py', 'real_config.py', 'hbm2e_2500.yaml'}:
            assert sha256(path) == digest, name

    noc_factor = 2 if variant in {'s512-external2x', 's512-noc2x'} else 1
    bandwidth = {name: f"{int(value.removesuffix('GB/s')) * noc_factor}GB/s"
                 for name, value in NETWORK_BANDWIDTH.items()}
    settings = dict(baseline=str(base), local_bytes_per_cycle=512 if variant == 's512-local2x' else 256,
                    hbm_clock='2.5GHz' if variant == 's512-external2x' else '1.25GHz',
                    network_bandwidth=bandwidth, frozen_provenance=str(base / 'provenance.json'))
    if variant == 's512-tu-feed2x':
        settings['tu_feed_bytes_per_cycle'] = 512
    if out.exists():
        assert sys.argv[2:] == ['--retry']
        assert json.loads((out / 'probe.json').read_text()) == settings
        assert not list(out.glob('hbm_out_node*.bin'))
        (out / 'sst.log').rename(out / 'sst-startup-failure.log')
    else:
        out.mkdir()
        for path in (*base.glob('ltcm_*.bin'), *(base / name for name in
                     ('program.bin', 'golden.bin', 'manifest.json', 'schedule.bin', 'residency.bin'))):
            os.link(path, out / path.name)
        (out / 'probe.json').write_text(json.dumps(settings, indent=2) + '\n')
    manifest = json.loads((out / 'manifest.json').read_text())
    size = (out / 'golden.bin').stat().st_size
    if not list(out.glob('hbm_init_node*.bin')):
        prepare_hbm(out, size, manifest['config']['hbm_node_mib'] << 20)
    libs = ':'.join(prov['library_paths'])
    env = {name: value for name, value in os.environ.items()
           if not name.startswith(('GOLEM_', 'HYBRID_'))}
    env.update(PREFILL_ENVIRONMENT)
    env.update(bandwidth)
    env.update(PREFILL_CRITICAL_SST_CONFIG='1', HYBRID_MANAGERS=str(manifest['config']['managers']),
               HYBRID_PROGRAM=str(out / 'program.bin'), HYBRID_OUTPUT=str(out / 'output.bin'),
               HYBRID_TRACE=str(out / 'trace.csv'), HYBRID_EVENTS=str(out / 'events.csv'),
               HYBRID_HOST_FP16_SIMD='1', HYBRID_REFERENCE_BACKEND='simd',
               GOLEM_REUSE_WINDOW_RETAIN_A='1', GOLEM_REUSE_WINDOW_A_PREFETCH='1',
               GOLEM_REUSE_WINDOW_EARLY_A='1', GOLEM_REUSE_WINDOW_B_WINDOW_BRIDGE='1',
               GOLEM_SST_ENABLE_ALL_STATS='1', GOLEM_RESOURCE_TRACE_COMPUTE_ONLY='1',
               GOLEM_GEMM_WAIT_DIAG='1',
               LD_LIBRARY_PATH=str(root / 'deps' / 'ramulator2-2.1') + ':' + libs)
    with (out / 'sst.log').open('w') as log:
        subprocess.run(['/local/sstcore/bin/sst', '--no-env-config', '--lib-path=' + libs,
                        str(Path(__file__).resolve())], env=env, stdout=log,
                       stderr=subprocess.STDOUT, check=True, timeout=3600)
    collect_hbm(out, size, sparse=True)
    result = validate(out)
    summarize_tu_utilization(out)
    for node in range(4):
        (out / f'hbm_init_node{node}.bin').unlink()
        (out / f'hbm_out_node{node}.bin').unlink()
    print(json.dumps({name: result[name] for name in
                     ('passed', 'bitwise_tensors', 'cache_exact', 'total_cycles', 'architecture_audit')}))
