"""Production Merlin mesh + Directory/MemController + Ramulator2 HBM."""
import json
import os
from pathlib import Path
import sys
import sst
sys.path.insert(0,str(Path(__file__).resolve().parent))
from architecture import TE_PARAMS, SFU_PARAMS, LTCM_LAYOUT, NETWORK_BANDWIDTH

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'test/golem/architecture'))
from noc_builder import MeshNoCBuilder

path=Path(os.environ['HYBRID_PROGRAM']).parent
config=json.loads((path/'manifest.json').read_text())['config']
if config.get('ltcm_prefill_a_overlap', False):
    raise ValueError('ltcm_prefill_a_overlap was withdrawn: the extra A gathering buffer had no modeled hardware allocation')
count=config['managers'];workers=count*4
node_mib=config.get('hbm_node_mib',128);node_bytes=node_mib<<20
sst.setProgramOption('timebase','1ps')
sst.setStatisticLoadLevel(1)
sst.setStatisticOutput('sst.statOutputCSV',{'filepath':str(path/'stats.csv')})
# Fixed per-manager worker layout: manager on y=0, four workers on y=1..4;
# four HBM nodes on y=5. Four managers use the same four memory nodes.
width=max(4,count)
# Reference run_noc_dma_pipeline.sh auto-loads configs/30_network.env.
bw, xbar_bw, gm_bw, hbm_nic_bw = (os.environ.get(name, NETWORK_BANDWIDTH[name]) for name in (
    'HYBRID_NOC_BW', 'HYBRID_NOC_XBAR_BW', 'HYBRID_GM_LINK_BW', 'HYBRID_HBM_NIC_BW'))
noc=MeshNoCBuilder(width,6,local_ports=1,link_bw=bw,xbar_bw=xbar_bw,flit_size='72B',
                   input_buf_size='128KB',output_buf_size='128KB',num_vns=3,
                   verify_topology=False).build()
c=sst.Component('hybrid_request','hybrid.Driver')
c.addParams({'attention_task_completion':int(config.get('attention_task_completion',False)), 'attention_q_reuse':int(config.get('attention_q_reuse',False)), 'attention_packed_local':int(config.get('attention_packed_local',False)), 'attention_kv_cache':int(config.get('attention_kv_cache',False)), 'attention_kv_prefetch':int(config.get('attention_kv_prefetch',False)), 'attention_deep':int(config.get('attention_deep',False)), 'attention_concurrent':int(config.get('attention_concurrent',False)), 'optimized_dataflow':int(config.get('optimized_dataflow',False)), 'dataflow_dir':str(Path(os.environ['HYBRID_PROGRAM']).parent)})
c.addParams({'managers':count,'program':os.environ['HYBRID_PROGRAM'],
             'output':os.environ['HYBRID_OUTPUT'],'trace':os.environ['HYBRID_TRACE'],
             'events':str(path/'events.csv'),'real_network':1,'dynamic_ltcm':int(bool(config.get('ltcm_segments'))),
             'ltcm_verify_frames':int(config.get('ltcm_verify_frames', False)),
             'ltcm_ffn_admission':config.get('ltcm_ffn_admission','off'),
             'ltcm_projection_groups':int(config.get('ltcm_projection_groups',False)),
             'ltcm_admission':config.get('ltcm_admission','existing'),
             'ltcm_logits_prefetch':config.get('ltcm_logits_prefetch',0),
             'ltcm_prefill_global_lookahead':int(config.get('ltcm_prefill_global_lookahead',False)),
             'ltcm_prefill_timed_weight':int(config.get('ltcm_prefill_timed_weight',False)),
             'ltcm_prefill_coordinate_lookahead':int(config.get('ltcm_prefill_coordinate_lookahead',False)),
             'ltcm_prefill_tile_scheduling':int(config.get('ltcm_prefill_tile_scheduling',False)),
             'prefill_kv_trace':int(config.get('prefill_kv_trace',False)),
             'ltcm_prefill_parallel_v_read':int(config.get('ltcm_prefill_parallel_v_read',False)),
             'ltcm_prefill_packed_v_source':int(config.get('ltcm_prefill_packed_v_source',False)),
             'ltcm_prefill_coalesce_resident_io':int(config.get('ltcm_prefill_coalesce_resident_io',True)),
             'ltcm_prefill_timed_kv':int(config.get('ltcm_prefill_timed_kv',False)),
             'ltcm_overlap_down_reads':int(config.get('ltcm_overlap_down_reads',False)),
             'ltcm_swiglu_groups':int(config.get('ltcm_swiglu_groups',False)),
             'ltcm_prefill_residency':int(config.get('ltcm_prefill_residency',False)),
             'ltcm_prefill_handoff':int(config.get('ltcm_prefill_handoff',False)),
             'ltcm_adaptive_handoff':int(config.get('ltcm_adaptive_handoff',False)),
             'ltcm_required_residency':int(config.get('ltcm_required_residency',False)),
             'ltcm_window_residency':int(config.get('ltcm_window_residency',False)),
             'ltcm_peer_activations':int(config.get('ltcm_peer_activations',False)),
             'ltcm_peer_down_stream':int(config.get('ltcm_peer_down_stream',False)),
             'ltcm_down_trace':int(config.get('ltcm_down_trace',False)),
             'ltcm_down_b_read_order':int(config.get('ltcm_down_b_read_order',False)),
             'ltcm_down_private_c':int(config.get('ltcm_down_private_c',False)),
             'ltcm_prefill_retry_down_window':int(config.get('ltcm_prefill_retry_down_window',False)),
             'ltcm_prefill_tile_stream':int(config.get('ltcm_prefill_tile_stream',False)),
             'ltcm_prefill_track_a_tiles':int(config.get('ltcm_prefill_track_a_tiles',False)),
             'ltcm_prefill_graph_a_reuse':int(config.get('ltcm_prefill_graph_a_reuse',False)),
             'ltcm_credit_retained_workspace':int(config.get('ltcm_credit_retained_workspace',False)),
             'ltcm_consumer_admission':int(config.get('ltcm_consumer_admission',False)),
             'ltcm_split_c_protection':int(config.get('ltcm_split_c_protection',False)),
             'ltcm_direct_packed_weights':int(config.get('ltcm_direct_packed_weights',False)),
             'ltcm_attention_tile_lookahead':int(config.get('ltcm_attention_tile_lookahead',False)),
             'ltcm_prefill_direct_a':int(config.get('ltcm_prefill_direct_a',False)),
             'ltcm_prefill_precise_a':int(config.get('ltcm_prefill_precise_a',False)),
             'ltcm_prefill_a_window':int(config.get('ltcm_prefill_a_window',False)),
             'ltcm_prefill_defer_window_c':int(config.get('ltcm_prefill_defer_window_c',False)),
             'ltcm_prefill_kv_release':int(config.get('ltcm_prefill_kv_release',False)),
             'ltcm_prefill_early_release':int(config.get('ltcm_prefill_early_release',False)),
             'ltcm_prefill_exchanges':int(config.get('ltcm_prefill_exchanges',False)),
             'ltcm_prefill_protect':int(config.get('ltcm_prefill_protect',False)),
             'ltcm_prefill_delayed_exchanges':int(config.get('ltcm_prefill_delayed_exchanges',False)),
             'ltcm_prefill_exchange_window':config.get('ltcm_prefill_exchange_window','off'),
             'ltcm_dma_landing_reuse':int(config.get('ltcm_dma_landing_reuse',False)),
             'ltcm_attention_admission':config.get('ltcm_attention_admission','off'),
             'ltcm_attention_directory_headroom':config.get('ltcm_attention_directory_headroom',16),
             'ltcm_attention_retry_cycles':config.get('ltcm_attention_retry_cycles',64),
             'ltcm_timeline':int(config.get('ltcm_timeline',False)),
             'ltcm_worker_release':int(config.get('ltcm_worker_release', False)),
             'ltcm_deadline_prefetch':int(config.get('ltcm_deadline_prefetch', False)),
             'ltcm_balance_vectors':int(config.get('ltcm_balance_vectors', False)),'hbm_node_bytes':node_bytes,'max_cycles':config.get('max_cycles',100000000)})

def memory(slot,index,core,router):
    gm=c.setSubComponent(slot,'golem.LTCM' if slot=='ltcm' else 'golem.GlobalMemory',index)
    sram=LTCM_LAYOUT['gm_sram']
    gm.addParams({'src_id':core,'network_endpoint_name':f'core{core}.global_memory','baseAddr':core*(2<<20),'size':LTCM_LAYOUT['gm_sram']['bytes'],'verbose':int(os.environ.get('HYBRID_DEBUG_GM','0')),
                  'num_vns':3,'link_bw':gm_bw,'buffer_length':'128KB',
                  'memNodeSize':f'{node_mib}MiB','memoryRouters':','.join(str(5*width+i) for i in range(4)),
                  'identityWindowBase':0,'dma_burst_bytes':4096,
                  'dma_read_max_inflight':16,'dma_read_retry_ticks':1000000,
                  'dma_read_max_retries':2,'local_access_clock':'1GHz',
                  'local_access_bytes_per_cycle':sram['bytes_per_cycle'],'local_access_base_latency_cycles':2,
                  'local_access_read_ports':sram['read_ports'],'local_access_write_ports':sram['write_ports'],
                  'local_access_queue_depth':64,'local_access_max_request_bytes':4096})
    nic=gm.setSubComponent('networkIF','merlin.linkcontrol')
    nic.addParams({'link_bw':gm_bw,'input_buf_size':'128KB','output_buf_size':'128KB'})
    noc.attach_local(router,(nic,'rtr_port','1ns'))
    gm.enableAllStatistics({'type':'sst.AccumulatorStatistic'})
    return gm

for g in range(count):
    memory('manager_global_memory',g,workers+g,g)
for w in range(workers):
    memory('ltcm',w,w,(w%4+1)*width+w//4)
    if config.get('ltcm_segments'):
        manager = c.setSubComponent('ltcm_manager', 'golem.LTCMManager', w)
        manager.addParams({'max_segments': config['ltcm_segments'],
                           'page_bytes': config.get('ltcm_page_bytes', 4096),
                           'directory_entries': config.get('ltcm_directory_entries', 64),
                           'length_encoding': config.get('ltcm_length_encoding', 'bytes'),
                           'rtl_timing': int(config.get('ltcm_rtl_timing', False)),
                           'fast_single_frame': int(config.get('ltcm_fast_single_frame', True))})
    a=c.setSubComponent('tile_unit','golem.TileUnitArray',w)
    a.addParams({'verbose':0,'core_id':w,'clock':'1GHz','numTileUnits':64,
                 'cusPerTileUnit':64,'matrixBroadcastMaxFanout':64,'tuKCapacity':64,
                 'inputOperandSize':4,'outputOperandSize':4,'modeledComputeCycles':64,'functionalCompute':1})
    t=c.setSubComponent('tile_engine','golem.TileEngineLocal',w)
    t.addParams({'verbose':0,'dtype_is_float':1,'output_mode':'fusion'})
    t.addParams(TE_PARAMS)
    sf=c.setSubComponent('sfu','golem.SFU',w)
    sf.addParams({'verbose':0,'core_id':w,'active_worker_cores':workers,
                  'internal_precision':'fp16','nonlinear_backend':'lut','norm_reduction':'tree'})

    sf.addParams(SFU_PARAMS)
    sf.addParams({'math_interleaving':int(os.environ.get('HYBRID_SFU_MATH_INTERLEAVING','0'))})
    # Scheduling experiments preserve the physical row banks and execution units.
    sf.addParams({'norm_admission_gap_cycles':int(os.environ.get('HYBRID_NORM_ADMISSION_GAP',str(SFU_PARAMS['norm_admission_gap_cycles']))),
                  'norm_active_rows':int(os.environ.get('HYBRID_NORM_ACTIVE_ROWS',str(SFU_PARAMS['norm_active_rows'])))})

for node in range(4):
    start=node*node_bytes;end=start+node_bytes-1
    dc=sst.Component(f'dirctrl_{node}','memHierarchy.DirectoryController')
    dc.addParams({'coherence_protocol':'MESI','entry_cache_size':256,
                   'addr_range_start':start,'addr_range_end':end,'debug':0,'debug_level':0})
    hi=dc.setSubComponent('highlink','memHierarchy.MemNIC')
    hi.addParams({'group':100+node,'sources':'1','network_bw':hbm_nic_bw,'num_vns':3,
                  'network_input_buffer_size':'128KB','network_output_buffer_size':'128KB',
                  'golem_dma_write_response_vn':2,'golem_dma_response_vn':1,
                  'golem_dma_credit_cap':128,'golem_dma_credit_chunk_bytes':4096})
    lo=dc.setSubComponent('lowlink','memHierarchy.MemLink')
    mc=sst.Component(f'memory_{node}','memHierarchy.MemController')
    mc.addParams({'clock':'1.25GHz','addr_range_start':start,'addr_range_end':end,
                  'backing':'mmap','initBacking':1,'backing_in_file':str(path/f'hbm_init_node{node}.bin'),
                  'backing_out_file':str(path/f'hbm_out_node{node}.bin'),'debug':0,'debug_level':0})
    mh=mc.setSubComponent('highlink','memHierarchy.MemLink')
    be=mc.setSubComponent('backend','memHierarchy.ramulator2')
    be.addParams({'mem_size':f'{node_mib}MiB','configFile':str(ROOT/'test/golem/architecture/ramulator/hbm2e_2500.yaml'),
                  'request_width':32,'address_offset':0,'backend_id':node})
    link=sst.Link(f'dir_mem_{node}');link.connect((lo,'port','1ns'),(mh,'port','1ns'))
    noc.attach_local(5*width+node,(hi,'port','1ns'))
    for component in (dc,hi,mc,be):component.enableAllStatistics({'type':'sst.AccumulatorStatistic'})

if config.get('prefill_rocc'):
    from prefill_guest_config import attach
    attach(c, path / 'prefill_guest')

(path/'resolved_network.json').write_text(json.dumps(dict(mesh=[width,6],link_bw=bw,
    xbar_bw=xbar_bw,gm_link_bw=gm_bw,hbm_nic_bw=hbm_nic_bw,
    ltcm_local_bytes_per_cycle=LTCM_LAYOUT['gm_sram']['bytes_per_cycle'],
    ltcm_read_ports=LTCM_LAYOUT['gm_sram']['read_ports'],ltcm_write_ports=LTCM_LAYOUT['gm_sram']['write_ports'],
    te_partial_c_read_bytes_per_cycle=TE_PARAMS['c_buffer_read_bytes_per_cycle'],
    te_partial_c_write_bytes_per_cycle=TE_PARAMS['c_buffer_write_bytes_per_cycle'],
    hbm_nodes=4,hbm_node_bytes=node_bytes,backend='ramulator2',hbm_config='hbm2e_2500.yaml',
    timebase='1ps',accelerator_clock='1GHz',ticks_per_cycle=1000,
    control='manager_dispatch_and_completion_over_production_GlobalMemory_NoC',
    mapping='4KiB_round_robin_pages_fixed_across_prefill_decode'),indent=2)+'\n')
