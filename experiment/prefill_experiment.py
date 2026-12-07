"""Run historical Prefill comparisons with explicit policy overrides."""

import prefill_optimized

# Existing replay scripts import this dictionary to supply old planner options.
PREFILL_LTCM_CONFIG = prefill_optimized.PREFILL_LTCM_CONFIG


def add_arguments(parser):
    parser.add_argument('--prefill-memory-policy',
                        choices=('control', 'reclaim', 'reuse', 'reuse-reclaim', 'reuse-reclaim-kv'),
                        default='reuse-reclaim-kv', help='Choose a historical Prefill control')


def select_policy(parser, args, pure_prefill):
    policy = args.prefill_memory_policy
    if not pure_prefill and policy not in ('control', 'reuse-reclaim-kv'):
        parser.error('Historical Prefill memory controls require pure Prefill')
    reuse = policy.startswith('reuse')
    return dict(
        prefill_memory_policy=policy,
        ltcm_prefill_retry_down_window=policy in ('reclaim', 'reuse-reclaim', 'reuse-reclaim-kv'),
        ltcm_prefill_norm_tiles=reuse,
        ltcm_prefill_track_a_tiles=reuse,
        ltcm_prefill_graph_a_reuse=reuse,
        ltcm_prefill_timed_kv=policy == 'reuse-reclaim-kv',
        ltcm_down_b_read_order=False,
        ltcm_down_private_c=False,
    )


def main(argv=None):
    prefill_optimized.main(argv, add_experiment_arguments=add_arguments,
                          select_experiment=select_policy)


if __name__ == '__main__':
    main()
