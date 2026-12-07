"""Run the standard Hybrid model and its fixed Prefill experiment configuration."""
import argparse
import json
import os
from pathlib import Path

from architecture import (LTCM_BASE_CONFIG, PREFILL_ENVIRONMENT, PREFILL_FFN_TILE_N,
                          PREFILL_LTCM_CONFIG, PREFILL_MODEL, PREFILL_SELECTED_CONFIG)
from scheduling import spread_vectors, tile_ffn_producers
from program import Program
from replay_pipeline import Replay
from run import run_prepared


def main(argv=None, *, add_experiment_arguments=None, select_experiment=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--prompt', type=int, default=512, help='Prompt length (default 512)')
    parser.add_argument('--decode', type=int, default=0, help='Number of Decode steps after Prefill')
    parser.add_argument('--source', type=Path, help='Replay an existing independently generated input/oracle')
    parser.add_argument('--xtilemc', type=Path, metavar='VANADIS_LIB_DIRECTORY',
                        help='Submit the request from a RISC-V guest')
    parser.add_argument('--ltcm-profile', choices=['off', 'events', 'shadow'], default='off')
    parser.add_argument('--ltcm-verify-frames', action='store_true',
                        help='Probe all LTCM frames with real data and DMA before starting Prefill')
    parser.add_argument('--ltcm-timeline', action='store_true',
                        help='Record task admission and scheduling in accelerator cycles')
    if add_experiment_arguments is not None:
        add_experiment_arguments(parser)
    parser.add_argument('--down-trace', action='store_true',
                        help='Trace Down operand readiness and weight/partial-C local read arbitration')
    parser.add_argument('--compact-artifacts', action='store_true',
                        help='Retain TU compute intervals only and write a sparse HBM output image')
    args = parser.parse_args(argv)
    if args.prompt < 1 or args.decode < 0:
        parser.error('prompt must be positive and decode must be nonnegative')
    if args.out.exists():
        parser.error(f'Output already exists: {args.out}')
    pure_prefill = args.decode == 0 and args.xtilemc is None
    if pure_prefill and args.ltcm_profile == 'shadow':
        parser.error('Use the allocator counters for dynamic LTCM; shadow assumes fixed addresses')
    if args.down_trace and not pure_prefill:
        parser.error('--down-trace requires pure Prefill')
    policy = PREFILL_SELECTED_CONFIG if select_experiment is None else select_experiment(parser, args, pure_prefill)
    if args.ltcm_verify_frames and not pure_prefill:
        parser.error('Frame probing requires dynamic LTCM')

    # The standard CLI isolates the selected policy from experimental switches.
    allowed = {'GOLEM_LTCM_SAMPLE_OCCUPANCY', 'HYBRID_HOST_FP16_SIMD', 'HYBRID_REFERENCE_BACKEND',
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
    # The input already has projection stripes. The replay flag records that
    # mapping after construction without splitting those same stripes again.
    program = Replay(source, pipeline=True, prefill=True, retain_prefill_input=True,
                     exact_dependencies=True)
    # Older replay manifests may still include removed experiment parameters.
    for key in ('ltcm_dma_landing_pool', 'ltcm_down_prefetch', 'ltcm_down_release',
                'ltcm_group_resident_tiles', 'ltcm_peer_down_segment_release',
                'ltcm_prefill_direct_gemv_weight'):
        program.config.pop(key, None)
    spread_vectors(program)
    tile_ffn_producers(program, PREFILL_FFN_TILE_N)
    program.config.update(LTCM_BASE_CONFIG, prefill_n_split=True,
                          ltcm_verify_frames=args.ltcm_verify_frames, ltcm_timeline=args.ltcm_timeline)
    if pure_prefill:
        program.config.update(PREFILL_LTCM_CONFIG)
        program.config.update(policy, ltcm_down_trace=args.down_trace)
        if args.prompt == 512:
            program.config['ltcm_attention_directory_headroom'] = 20
    if args.compact_artifacts:
        program.config['compact_artifacts'] = True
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
