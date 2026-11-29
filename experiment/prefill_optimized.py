"""Run the standard Hybrid model with the final_share_scatter policy."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

from architecture import PREFILL_ENVIRONMENT, PREFILL_FFN_TILE_N, PREFILL_MODEL
from scheduling import place_ffn_row_blocks, spread_vectors, tile_ffn_producers
from program import Program
from replay_pipeline import Replay
from run import run_prepared


LTCM_PRESETS = {
    'projection': {'ltcm': 'segmented', 'ltcm_ffn_admission': 'joint',
                   'ltcm_projection_groups': True, 'ltcm_attention_admission': 'headroom'},
    'unified': {'ltcm': 'segmented', 'ltcm_ffn_admission': 'joint',
                'ltcm_projection_groups': True, 'ltcm_admission': 'all',
                'ltcm_overlap_down_reads': True, 'ltcm_attention_admission': 'headroom'},
}
LTCM_DEFAULTS = {
    'ltcm': 'fixed', 'ltcm_ffn_admission': 'off', 'ltcm_projection_groups': False,
    'ltcm_attention_admission': 'off', 'ltcm_admission': 'existing',
    'ltcm_overlap_down_reads': False, 'ltcm_logits_prefetch': 0, 'ltcm_swiglu_groups': False,
    'ltcm_prefill_residency': False, 'ltcm_prefill_handoff': False,
    'ltcm_adaptive_handoff': False,
    'ltcm_required_residency': False,
    'ltcm_window_residency': False,
    'ltcm_dma_landing_reuse': False,
    'ltcm_attention_directory_headroom': 16,
}


def run_ltcm_suite(out, prompts, source, jobs):
    root = Path(__file__).resolve().parents[1]
    runner = root / 'experiment/run.py'
    out = out.resolve()
    if source:
        source = source.resolve()
        config = json.loads((source / 'manifest.json').read_text())['config']
        if (config['prompt'], config['decode']) != (prompts[0], 0):
            raise ValueError('Suite source must match the prompt length and contain only Prefill')
    out.mkdir(parents=True)
    env = dict(os.environ, HYBRID_BUILD_DIRECTORY=str(out / 'build'))
    variants = (
        ('fixed', ()),
        ('projection', ('--ltcm-preset', 'projection')),
        ('unified', ('--ltcm-preset', 'unified')),
        ('unified-prefetch', ('--ltcm-preset', 'unified', '--ltcm-logits-prefetch', '1')),
    )
    def run_variant(prompt, replay, variant):
        name, options = variant
        path = out / f's{prompt}-{name}'
        command = [sys.executable, str(runner), '--prompt', str(prompt), '--decode', '0',
                   '--out', str(path), '--ltcm-timeline', *options]
        if replay:
            command.extend(['--source', str(replay)])
        print(f'Running S{prompt} {name}', flush=True)
        subprocess.run(command, cwd=root, env=env, check=True)
        return str(path)

    paths = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for prompt in prompts:
            pending = variants
            replay = source
            if replay is None:
                paths.append(run_variant(prompt, None, variants[0]))
                replay = out / f's{prompt}-fixed_source'
                pending = variants[1:]
            runs = [pool.submit(run_variant, prompt, replay, variant) for variant in pending]
            paths.extend(run.result() for run in runs)
    summary = out / 'summary.json'
    subprocess.run([sys.executable, str(root / 'scripts/ltcm_profile/timeline.py'), *paths,
                    '--out', str(summary)], cwd=root, check=True)
    for result in json.loads(summary.read_text()):
        print(f"{Path(result['run']).name}  TTFT {result['ttft_cycles']:,} cycles  "
              f"TU {result['prefill_tu_utilization']:.3f}%")
    print(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--prompt', type=int, help='Prompt length (default 512, or 512 and 1024 for the suite)')
    parser.add_argument('--decode', type=int, default=0, help='Number of Decode steps after Prefill')
    parser.add_argument('--source', type=Path, help='Replay an existing independently generated input/oracle')
    parser.add_argument('--xtilemc', type=Path, metavar='VANADIS_LIB_DIRECTORY',
                        help='Submit the request from a RISC-V guest')
    parser.add_argument('--current-build', action='store_true',
                        help='Use the current simulator sources (the default)')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--ltcm-preset', choices=LTCM_PRESETS, help='Select a pure Prefill LTCM configuration')
    mode.add_argument('--ltcm-suite', action='store_true',
                      help='Run paired pure Prefill LTCM configurations and write summary.json')
    parser.add_argument('--ltcm-suite-jobs', type=int,
                        help='Maximum concurrent simulator processes (default 1)')
    parser.add_argument('--ltcm', choices=['fixed', 'online', 'contiguous', 'segmented'],
                        help='Worker LTCM allocation policy')
    parser.add_argument('--ltcm-profile', choices=['off', 'events', 'shadow'], default='off')
    parser.add_argument('--ltcm-verify-frames', action='store_true',
                        help='Probe all LTCM frames with real data and DMA before starting the request')
    parser.add_argument('--ltcm-release', choices=['task', 'worker'], default='task',
                        help='Close reader credits on manager retirement or worker completion')
    parser.add_argument('--ltcm-prefetch', choices=['existing', 'deadline'], default='existing',
                        help='Prefetch policy for the dynamic LTCM experiment')
    parser.add_argument('--ltcm-scan-single-frames', action='store_true',
                        help='Use the bitmap scanner for single frames instead of the priority encoder')
    parser.add_argument('--ltcm-balance-vectors', action='store_true',
                        help='Run independent HBM-backed Norm/RoPE on an idle sibling worker')
    parser.add_argument('--ltcm-ffn-admission', choices=['off', 'headroom', 'joint'],
                        help='Use DAG-derived Gate/Up pairs to adjust or jointly admit FFN outputs')
    parser.add_argument('--ltcm-projection-groups', action=argparse.BooleanOptionalAction,
                        help='Admit a complete same-worker RMSNorm input for Q/K/V')
    parser.add_argument('--ltcm-admission', choices=['existing', 'demand', 'attention', 'all'],
                        help='Use live DMA/workspace needs, then add Attention and FFN groups')
    parser.add_argument('--ltcm-logits-prefetch', type=int, choices=[0, 1],
                        help='Number of extra 8 KiB Prefill LM head weight tiles staged per worker')
    parser.add_argument('--ltcm-overlap-down-reads', action=argparse.BooleanOptionalAction,
                        help='Overlap fragments of mixed LTCM/HBM FFN Down inputs')
    parser.add_argument('--ltcm-swiglu-groups', action=argparse.BooleanOptionalAction,
                        help='Share a dynamic LTCM directory entry across adjacent SwiGLU outputs')
    parser.add_argument('--ltcm-prefill-residency', action=argparse.BooleanOptionalAction,
                        help='Share LTCM directory entries and overlap mixed reads across Prefill')
    parser.add_argument('--ltcm-prefill-handoff', action=argparse.BooleanOptionalAction,
                        help='Pipeline LTCM reads for connected Prefill operators')
    parser.add_argument('--ltcm-adaptive-handoff', action=argparse.BooleanOptionalAction,
                        help='Limit Prefill resident reads according to local-port and DMA pressure')
    parser.add_argument('--ltcm-required-residency', action=argparse.BooleanOptionalAction,
                        help='Reserve LTCM for complete single-reader Prefill GEMM inputs')
    parser.add_argument('--ltcm-window-residency', action=argparse.BooleanOptionalAction,
                        help='Jointly admit a Prefill input and consumer workspace when production can start')
    parser.add_argument('--ltcm-ffn-row-blocks', action='store_true',
                        help='Run 32-token same-worker FFN blocks with joint LTCM residency')
    parser.add_argument('--ltcm-peer-activations', action='store_true',
                        help='Forward eligible Prefill FFN activations through the worker NoC')
    parser.add_argument('--ltcm-prefill-exchanges', action='store_true',
                        help='Enable DAG-planned Prefill LTCM exchanges across operators')
    parser.add_argument('--ltcm-prefill-protect', action='store_true',
                        help='Protect upcoming Prefill handoffs from competing exchange replicas')
    parser.add_argument('--ltcm-prefill-delayed-exchanges', action='store_true',
                        help='Fill distant exchange replicas near consumer readiness')
    parser.add_argument('--ltcm-dma-landing-reuse', action=argparse.BooleanOptionalAction,
                        help='Reuse individually allocated DMA landing pages after completion')
    parser.add_argument('--compact-artifacts', action='store_true',
                        help='Retain TU compute intervals only and write a sparse HBM output image')
    parser.add_argument('--ltcm-attention-admission',
                        choices=['off', 'headroom', 'retry', 'dma-credit', 'consumer'],
                        help='Adjust admission for same-worker Prefill Attention state consumed by the next KV tile')
    parser.add_argument('--ltcm-attention-directory-headroom', type=int, choices=range(64),
                        metavar='ENTRIES')
    parser.add_argument('--ltcm-attention-retry-cycles', type=int, default=64)
    parser.add_argument('--ltcm-timeline', action='store_true',
                        help='Record task admission and scheduling in accelerator cycles')
    args = parser.parse_args()
    if (args.prompt is not None and args.prompt < 1) or args.decode < 0:
        parser.error('prompt must be positive and decode must be nonnegative')
    if args.out.exists():
        parser.error(f'Output already exists: {args.out}')
    if args.ltcm_suite_jobs is not None and (not args.ltcm_suite or args.ltcm_suite_jobs < 1):
        parser.error('--ltcm-suite-jobs must be positive and used with --ltcm-suite')
    if args.ltcm_suite:
        if args.decode:
            parser.error('The LTCM suite requires --decode 0')
        if args.source and args.prompt is None:
            parser.error('--source requires one --prompt in the LTCM suite')
        if (any(getattr(args, key) is not None for key in LTCM_DEFAULTS) or args.xtilemc
                or args.ltcm_profile != 'off' or args.ltcm_verify_frames
                or args.ltcm_release != 'task' or args.ltcm_prefetch != 'existing'
                or args.ltcm_scan_single_frames or args.ltcm_balance_vectors
                or args.ltcm_attention_retry_cycles != 64 or args.compact_artifacts
                or args.ltcm_ffn_row_blocks or args.ltcm_peer_activations or args.ltcm_prefill_exchanges
                or args.ltcm_prefill_protect or args.ltcm_prefill_delayed_exchanges):
            parser.error('The LTCM suite supplies the control policy for each run. '
                         'Use --ltcm-preset for individual overrides.')
        run_ltcm_suite(args.out, (args.prompt,) if args.prompt is not None else (512, 1024),
                       args.source, args.ltcm_suite_jobs or 1)
        return
    args.prompt = 512 if args.prompt is None else args.prompt
    settings = {**LTCM_DEFAULTS, **LTCM_PRESETS.get(args.ltcm_preset, {})}
    if args.ltcm_preset:
        if args.decode:
            parser.error('LTCM presets require --decode 0')
        if args.prompt == 512:
            settings['ltcm_attention_directory_headroom'] = 20
        args.ltcm_timeline = True
    for name, value in settings.items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    if args.ltcm_attention_retry_cycles < 0:
        parser.error('The Attention retry window must be nonnegative')
    if args.ltcm_attention_admission not in ('headroom', 'retry') and args.ltcm_attention_directory_headroom != 16:
        parser.error('A custom Attention directory headroom requires headroom or retry admission')
    if args.ltcm_attention_admission != 'retry' and args.ltcm_attention_retry_cycles != 64:
        parser.error('A custom Attention retry window requires retry admission')
    if args.ltcm not in ('contiguous', 'segmented') and (
        args.ltcm_release != 'task' or args.ltcm_prefetch != 'existing' or args.ltcm_scan_single_frames
        or args.ltcm_balance_vectors or args.ltcm_ffn_admission != 'off'
        or args.ltcm_attention_admission != 'off' or args.ltcm_projection_groups
        or args.ltcm_admission != 'existing' or args.ltcm_logits_prefetch or args.ltcm_overlap_down_reads
    ):
        parser.error('These control policies require dynamic LTCM')
    if args.ltcm_swiglu_groups and args.ltcm != 'segmented':
        parser.error('SwiGLU groups require segmented LTCM')
    if args.ltcm_prefill_residency and (args.ltcm != 'segmented' or args.ltcm_swiglu_groups):
        parser.error('Prefill residency requires segmented LTCM and its own grouping policy')
    if args.ltcm_prefill_handoff and not args.ltcm_prefill_residency:
        parser.error('Prefill handoff requires Prefill residency')
    if args.ltcm_adaptive_handoff and not args.ltcm_prefill_handoff:
        parser.error('Adaptive handoff requires Prefill handoff')
    if args.ltcm_required_residency and not args.ltcm_prefill_residency:
        parser.error('Required residency needs the Prefill residency policy')
    if args.ltcm_ffn_row_blocks:
        if args.decode:
            parser.error('FFN row blocks require --decode 0')
        args.ltcm_window_residency = True
        args.ltcm_timeline = True
    if args.ltcm_prefill_protect and not args.ltcm_prefill_exchanges:
        parser.error('Prefill handoff protection requires --ltcm-prefill-exchanges')
    if args.ltcm_prefill_delayed_exchanges and not args.ltcm_prefill_protect:
        parser.error('Delayed exchanges require --ltcm-prefill-protect')
    if args.ltcm_prefill_exchanges:
        args.ltcm_peer_activations = True
    if args.ltcm_peer_activations:
        if args.decode or not args.ltcm_prefill_residency or args.ltcm_ffn_row_blocks:
            parser.error('Peer activations require --decode 0 and --ltcm-prefill-residency with the original FFN mapping')
        args.ltcm_timeline = True
    if args.ltcm_window_residency and (not args.ltcm_prefill_residency or args.ltcm_required_residency):
        parser.error('Window residency requires Prefill residency and its own admission policy')
    if args.ltcm_dma_landing_reuse and (args.ltcm not in ('contiguous', 'segmented') or args.decode):
        parser.error('DMA landing reuse requires dynamic LTCM and --decode 0')
    if args.decode and (args.ltcm_admission != 'existing' or args.ltcm_logits_prefetch
                        or args.ltcm_overlap_down_reads or args.ltcm_swiglu_groups or args.ltcm_prefill_residency):
        parser.error('The demand admission and logits prefetch experiments require --decode 0')
    if args.ltcm_verify_frames and args.ltcm not in ('contiguous', 'segmented'):
        parser.error('Frame probing requires dynamic LTCM')
    if args.ltcm in ('contiguous', 'segmented') and args.ltcm_profile == 'shadow':
        parser.error('Use the allocator counters for dynamic LTCM; shadow assumes fixed addresses')
    # The standard CLI isolates the selected policy from experimental switches.
    allowed = {'HYBRID_HOST_FP16_SIMD', 'HYBRID_REFERENCE_BACKEND',
               'HYBRID_BUILD_DIRECTORY', 'HYBRID_RISCV_CXX', 'HYBRID_REPLAY_IMAGE'}
    for key in list(os.environ):
        if key.startswith(('GOLEM_', 'HYBRID_')) and key not in allowed:
            del os.environ[key]
    os.environ.setdefault('HYBRID_HOST_FP16_SIMD', '1')
    os.environ.setdefault('HYBRID_REFERENCE_BACKEND', 'simd')
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    if args.xtilemc:
        os.environ['HYBRID_PREFILL_ROCC'] = '1'
        os.environ['HYBRID_VANADIS_LIB_DIRECTORY'] = str(args.xtilemc.resolve())

    source = args.source
    if source is None:
        source = args.out.resolve().with_name(args.out.name + '_source')
        if source.exists():
            parser.error(f'Source already exists; use --source to reuse: {source}')
        Program(prompt=args.prompt, decode=args.decode, capacity=args.prompt + args.decode + 3,
                **PREFILL_MODEL).build().save(source)
    else:
        config = json.loads((source / 'manifest.json').read_text())['config']
        if (config['prompt'], config['decode']) != (args.prompt, args.decode):
            parser.error('--source prompt and Decode steps must match --prompt and --decode')

    os.environ.update(PREFILL_ENVIRONMENT)
    if args.ltcm_profile != 'off':
        os.environ['GOLEM_LTCM_PROFILE'] = args.ltcm_profile
    if args.ltcm == 'online':
        os.environ.update(GOLEM_LTCM_ONLINE_REUSE='1', HYBRID_LTCM_REUSE_LAYOUT='original',
                          GOLEM_LTCM_CREDIT_WIDTH='2', GOLEM_LTCM_CREDIT_DEPTH='16',
                          GOLEM_LTCM_HW_ASSIST='1')
    # The input already has projection stripes. The replay flag records that
    # mapping after construction without splitting those same stripes again.
    program = Replay(source, pipeline=True, prefill=True, retain_prefill_input=True,
                     exact_dependencies=True)
    spread_vectors(program)
    tile_ffn_producers(program, PREFILL_FFN_TILE_N)
    if args.ltcm_ffn_row_blocks:
        place_ffn_row_blocks(program)
    program.config['prefill_n_split'] = True
    program.config['ltcm_policy'] = args.ltcm
    if args.ltcm_preset:
        program.config['ltcm_preset'] = args.ltcm_preset
    program.config['ltcm_ffn_admission'] = args.ltcm_ffn_admission
    if args.ltcm_projection_groups:
        program.config['ltcm_projection_groups'] = True
    program.config['ltcm_admission'] = args.ltcm_admission
    program.config['ltcm_logits_prefetch'] = args.ltcm_logits_prefetch
    program.config['ltcm_overlap_down_reads'] = args.ltcm_overlap_down_reads
    if args.ltcm_swiglu_groups:
        program.config['ltcm_swiglu_groups'] = True
    if args.ltcm_prefill_residency:
        program.config['ltcm_prefill_residency'] = True
        program.config['ltcm_prefill_handoff'] = args.ltcm_prefill_handoff
        program.config['ltcm_adaptive_handoff'] = args.ltcm_adaptive_handoff
    if args.ltcm_required_residency:
        program.config['ltcm_required_residency'] = True
    if args.ltcm_window_residency:
        program.config['ltcm_window_residency'] = True
    if args.ltcm_peer_activations:
        program.config['ltcm_peer_activations'] = True
    if args.ltcm_prefill_exchanges:
        program.config['ltcm_prefill_exchanges'] = True
    if args.ltcm_prefill_protect:
        program.config['ltcm_prefill_protect'] = True
    if args.ltcm_prefill_delayed_exchanges:
        program.config['ltcm_prefill_delayed_exchanges'] = True
    if args.ltcm_dma_landing_reuse:
        program.config['ltcm_dma_landing_reuse'] = True
    if args.compact_artifacts:
        program.config['compact_artifacts'] = True
    program.config['ltcm_attention_admission'] = args.ltcm_attention_admission
    program.config.update(ltcm_attention_directory_headroom=args.ltcm_attention_directory_headroom,
                          ltcm_attention_retry_cycles=args.ltcm_attention_retry_cycles,
                          ltcm_timeline=args.ltcm_timeline)
    program.config.update(ltcm_verify_frames=args.ltcm_verify_frames,
                          ltcm_worker_release=args.ltcm_release == 'worker',
                          ltcm_deadline_prefetch=args.ltcm_prefetch == 'deadline',
                          ltcm_fast_single_frame=not args.ltcm_scan_single_frames,
                          ltcm_balance_vectors=args.ltcm_balance_vectors)
    program.config['ltcm_segments'] = {'contiguous': 1, 'segmented': 8}.get(args.ltcm, 0)
    out = args.out.resolve()
    result = run_prepared(program, out, sim_timeout=7200, max_cycles=10000000000)
    print(json.dumps({key: result[key] for key in (
        'passed', 'bitwise_tensors', 'cache_exact', 'total_cycles', 'architecture_audit'
    )}, indent=2), flush=True)
    candidate = {
        'nonblocking': PREFILL_ENVIRONMENT['GOLEM_ATTENTION_NONBLOCKING_PREFETCH'] == '1',
        'packed_p': PREFILL_ENVIRONMENT['GOLEM_ATTENTION_PACKED_P_OUTPUT'] == '1',
        'predication': PREFILL_ENVIRONMENT['GOLEM_ATTENTION_EXP_PREDICATION'] == '1',
        'band_stream': PREFILL_ENVIRONMENT['GOLEM_ATTENTION_BAND_STREAM'] == '1',
        'output_rows': int(PREFILL_ENVIRONMENT['GOLEM_ATTENTION_OUTPUT_BAND_ROWS']),
    }
    (out / 'candidate.json').write_text(json.dumps(candidate, indent=2) + '\n')


if __name__ == '__main__':
    main()
