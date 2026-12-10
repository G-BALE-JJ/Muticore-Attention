"""Canonical current worker resource contract, shared by both backends."""
SFU_PARAMS = dict(accelerator_clock_hz=1000000000,internal_precision='fp16',
                  nonlinear_backend='lut',norm_reduction='tree',execution_replicas=1,
                  special_replicas=4,lut_exp_ports=1,lut_reciprocal_ports=1,
                  attention_softmax_overlap=1,attention_reduction_overlap=1,
                  vector_lanes=16,vector_op_lanes=16,exp_lanes=16,reciprocal_lanes=16,
                  row_contexts=64,vector_row_contexts=4,vector_fifo_elements=64,
                  vector_max_requests=8,vector_buffer_read_elements=32,
                  vector_buffer_write_elements=16,vector_row_buffer_bytes=65536,
                  vector_staging_bytes=262144,norm_active_rows=4,
                  norm_credit_policy='rr',norm_admission_gap_cycles=1024,
                  norm_gamma_dag=1,attention_fused_control=1)
CONTRACT = dict(version='hybrid-te-sfu-v5-20261109',tu_per_worker=64,
                special_banks_per_worker=4,fp16_alu_lanes_per_worker=32,
                te_converters_per_worker=1,sfu_converters_per_worker=0,
                converter_lanes=32,converter_latency_cycles=2,converter_ii_cycles=1,
                converter_inflight_beats=2,rom_bytes_per_special_bank=22528,
                rom_bytes_per_worker=90112,rom_functions=['exp','silu','sqrt','rcp'],
                rsqrt='fp16_sqrt_then_fp16_rcp',silu_max_abs_budget=0.001,
                rounding='rne',subnormals='gradual',extra_payload_fifo_bytes=0,
                extra_memory_ports=0,latency_basis='architectural_assumption')

# LTCM names the existing local memory hierarchy, not a new unified SRAM.
# These regions retain their original owners, ports, lifetimes and addresses.
LTCM_LAYOUT = dict(
    gm_sram=dict(bytes=2*1024*1024,owner='ltcm',address_space='worker_local_gm',
                 bytes_per_cycle=256,read_ports=1,write_ports=1,
                 implementation='GlobalMemoryImplement',role='DMA staging and shared local tensors'),
    te_partial_c_sram=dict(bytes=65536,read_bytes_per_cycle=256,write_bytes_per_cycle=256,
                           owner='tile_engine',address_space='te_private',
                           role='Existing TE partial-C storage'),
    sfu_row_sram=dict(bytes=65536,owner='sfu',address_space='sfu_private',
                      role='Existing vector row banks'),
    sfu_staging_sram=dict(bytes=262144,owner='sfu',address_space='sfu_private',
                          role='Existing descriptor input/output/coefficient staging'))

TE_PARAMS = dict(accelerator_clock_hz=1000000000,input_conversion=1,
                 convert_lanes=32,convert_latency=2,convert_ii=1,convert_depth=2,
                 c_buffer_bytes=LTCM_LAYOUT['te_partial_c_sram']['bytes'],
                 c_buffer_read_bytes_per_cycle=LTCM_LAYOUT['te_partial_c_sram']['read_bytes_per_cycle'],
                 c_buffer_write_bytes_per_cycle=LTCM_LAYOUT['te_partial_c_sram']['write_bytes_per_cycle'])

NETWORK_BANDWIDTH = {
    'HYBRID_NOC_BW': '512GB/s',
    'HYBRID_NOC_XBAR_BW': '1024GB/s',
    'HYBRID_GM_LINK_BW': '256GB/s',
    'HYBRID_HBM_NIC_BW': '512GB/s',
}

# Accepted final_share_scatter policy. The low-level interfaces still accept
# caller-supplied scheduling options for custom workloads and comparisons.
PREFILL_MODEL = dict(
    managers=4, layers=2, heads=32, kv_heads=8, dim=64, intermediate=8192,
    vocab=128256, seed=11, decode_mapping='parallel_n_prefetch', hbm_node_mib=2048,
    optimized_dataflow=True, gemv_pipeline=True, packed_weights=True,
    retain_prefill_input=True, prefill_n_split=True, exact_dependencies=True,
)
PREFILL_FFN_TILE_N = 512
PREFILL_ENVIRONMENT = {
    **NETWORK_BANDWIDTH,
    'HYBRID_NORM_ADMISSION_GAP': str(SFU_PARAMS['norm_admission_gap_cycles']),
    'HYBRID_NORM_ACTIVE_ROWS': str(SFU_PARAMS['norm_active_rows']),
    'HYBRID_SFU_MATH_INTERLEAVING': '0',
    'HYBRID_SHARED_ORACLE': '1',
    'HYBRID_ATTENTION_PIPELINE': '0',
    'HYBRID_ATTENTION_CONCURRENT': '1',
    'HYBRID_ATTENTION_RESIDENCY': '1',
    'HYBRID_ATTENTION_DEEP': '1',
    'HYBRID_ATTENTION_PACKED_LOCAL': '1',
    'HYBRID_ATTENTION_TASK_COMPLETION': '1',
    'HYBRID_ATTENTION_DIRECT_SCORE': '1',
    'HYBRID_ATTENTION_KV_CACHE': '1',
    'HYBRID_ATTENTION_KV_PREFETCH': '1',
    'HYBRID_ATTENTION_KV_AFFINITY': '1',
    'HYBRID_ATTENTION_Q_REUSE': '0',
    'HYBRID_ATTENTION_SOFTMAX_LOOKAHEAD': '1',
    'GOLEM_ATTENTION_NONBLOCKING_PREFETCH': '1',
    'GOLEM_ATTENTION_PACKED_P_OUTPUT': '1',
    'GOLEM_ATTENTION_EXP_PREDICATION': '0',
    'GOLEM_ATTENTION_BAND_STREAM': '1',
    'GOLEM_ATTENTION_OUTPUT_BAND_ROWS': '16',
    'GOLEM_REUSE_WINDOW_PIN_FIRST_A_WINDOW': '1',
    'GOLEM_REUSE_WINDOW_SCATTER_WAVE': '1',
    'GOLEM_HYBRID_WEIGHT_SHARE': '2',
    'GOLEM_HYBRID_WEIGHT_SHARE_TILED': '1',
    'GOLEM_FFN_PIN_INPUT_ACROSS_TASKS': '1',
    'GOLEM_FFN_PRODUCER_PIPELINE': '1',
    'GOLEM_FFN_ROTATE_RESIDENT': '1',
    'GOLEM_FFN_OUTPUT_PIPELINE': '1',
    'GOLEM_REUSE_WINDOW_OUTPUT_OVERLAP': '1',
    'GOLEM_HYBRID_GEMM_DIAGNOSTICS': '1',
    'GOLEM_ATTENTION_MATH_TRACE': '0',
    'GOLEM_CRITICAL_PATH_TRACE': '1',
    'GOLEM_RESOURCE_TRACE_DOMAINS': 'array',
}

LTCM_BASE_CONFIG = {
    'ltcm_policy': 'fixed',
    'ltcm_segments': 0,
    'ltcm_ffn_admission': 'off',
    'ltcm_admission': 'existing',
    'ltcm_logits_prefetch': 0,
    'ltcm_overlap_down_reads': False,
    'ltcm_attention_admission': 'off',
    'ltcm_attention_directory_headroom': 16,
    'ltcm_attention_retry_cycles': 64,
    'ltcm_worker_release': False,
    'ltcm_deadline_prefetch': False,
    'ltcm_fast_single_frame': True,
    'ltcm_balance_vectors': False,
}

PREFILL_LTCM_CONFIG = {
    'ltcm_policy': 'segmented',
    'ltcm_segments': 8,
    'ltcm_prefill_coalesce_resident_io': True,
    'ltcm_ffn_admission': 'joint',
    'ltcm_projection_groups': True,
    'ltcm_admission': 'all',
    'ltcm_overlap_down_reads': True,
    'ltcm_attention_admission': 'headroom',
    'ltcm_prefill_residency': True,
    'ltcm_prefill_handoff': False,
    'ltcm_adaptive_handoff': False,
    'ltcm_peer_activations': True,
    'ltcm_peer_down_stream': True,
    'ltcm_prefill_tile_stream': True,
    'ltcm_prefill_direct_a': True,
    'ltcm_prefill_precise_a': True,
    'ltcm_prefill_producer_a': True,
    'ltcm_prefill_a_window': True,
    'ltcm_prefill_defer_window_c': True,
    'ltcm_prefill_kv_release': True,
    'ltcm_prefill_exchanges': True,
    'ltcm_prefill_protect': True,
    'ltcm_prefill_delayed_exchanges': True,
    'ltcm_prefill_exchange_window': 'reused',
    'ltcm_dma_landing_reuse': True,
    'ltcm_timeline': True,
}


# Same-build end-to-end acceptance on S512 and S1024.
PREFILL_SELECTED_CONFIG = {
    'prefill_memory_policy': 'reuse-reclaim-kv',
    'ltcm_prefill_norm_tiles': True,
    'ltcm_prefill_track_a_tiles': True,
    'ltcm_prefill_graph_a_reuse': True,
    'ltcm_prefill_retry_down_window': True,
    'ltcm_prefill_timed_kv': True,
    'ltcm_down_b_read_order': True,
    'ltcm_down_private_c': True,
}
