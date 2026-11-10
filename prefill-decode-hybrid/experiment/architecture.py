"""Canonical current worker resource contract, shared by both backends."""
TE_PARAMS = dict(accelerator_clock_hz=1000000000,input_conversion=1,
                 convert_lanes=32,convert_latency=2,convert_ii=1,convert_depth=2)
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
                 implementation='GlobalMemoryImplement',role='DMA staging and shared local tensors'),
    te_partial_c_sram=dict(bytes=65536,owner='tile_engine',address_space='te_private',
                           role='Existing TE partial-C storage'),
    sfu_row_sram=dict(bytes=65536,owner='sfu',address_space='sfu_private',
                      role='Existing vector row banks'),
    sfu_staging_sram=dict(bytes=262144,owner='sfu',address_space='sfu_private',
                          role='Existing descriptor input/output/coefficient staging'))
