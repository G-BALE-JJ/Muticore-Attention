"""Production Merlin mesh + Directory/MemController + Ramulator2 HBM."""
import json
import os
from pathlib import Path
import sys
import sst
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from architecture import TE_PARAMS, SFU_PARAMS, LTCM_LAYOUT

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'test/golem/architecture'))
from noc_builder import MeshNoCBuilder

path=Path(os.environ['HYBRID_PROGRAM']).parent
config=json.loads((path/'manifest.json').read_text())['config']
count=config['managers'];workers=count*4
node_mib=config.get('hbm_node_mib',128);node_bytes=node_mib<<20
sst.setProgramOption('timebase','1ps')
sst.setStatisticLoadLevel(1)
sst.setStatisticOutput('sst.statOutputCSV',{'filepath':str(path/'stats.csv')})
# Fixed per-manager worker layout: manager on y=0, four workers on y=1..4;
# four HBM nodes on y=5. Four managers use the same four memory nodes.
width=max(4,count)
# Reference run_noc_dma_pipeline.sh auto-loads configs/30_network.env.
bw=os.environ.get('HYBRID_NOC_BW','512GB/s')
xbar_bw=os.environ.get('HYBRID_NOC_XBAR_BW','1024GB/s')
gm_bw=os.environ.get('HYBRID_GM_LINK_BW','256GB/s')
hbm_nic_bw=os.environ.get('HYBRID_HBM_NIC_BW','512GB/s')
noc=MeshNoCBuilder(width,6,local_ports=1,link_bw=bw,xbar_bw=xbar_bw,flit_size='72B',
                   input_buf_size='128KB',output_buf_size='128KB',num_vns=3,
                   verify_topology=False).build()
c=sst.Component('hybrid_request','hybrid.Driver')
c.addParams({'attention_task_completion':int(config.get('attention_task_completion',False)), 'attention_q_reuse':int(config.get('attention_q_reuse',False)), 'attention_packed_local':int(config.get('attention_packed_local',False)), 'attention_kv_cache':int(config.get('attention_kv_cache',False)), 'attention_kv_prefetch':int(config.get('attention_kv_prefetch',False)), 'attention_deep':int(config.get('attention_deep',False)), 'attention_concurrent':int(config.get('attention_concurrent',False)), 'optimized_dataflow':int(config.get('optimized_dataflow',False)), 'dataflow_dir':str(Path(os.environ['HYBRID_PROGRAM']).parent)})
c.addParams({'managers':count,'program':os.environ['HYBRID_PROGRAM'],
             'output':os.environ['HYBRID_OUTPUT'],'trace':os.environ['HYBRID_TRACE'],
             'events':str(path/'events.csv'),'real_network':1,'hbm_node_bytes':node_bytes,'max_cycles':config.get('max_cycles',100000000)})

def memory(slot,index,core,router):
    gm=c.setSubComponent(slot,'golem.LTCM' if slot=='ltcm' else 'golem.GlobalMemory',index)
    gm.addParams({'src_id':core,'network_endpoint_name':f'core{core}.global_memory','baseAddr':core*(2<<20),'size':LTCM_LAYOUT['gm_sram']['bytes'],'verbose':int(os.environ.get('HYBRID_DEBUG_GM','0')),
                  'num_vns':3,'link_bw':gm_bw,'buffer_length':'128KB',
                  'memNodeSize':f'{node_mib}MiB','memoryRouters':','.join(str(5*width+i) for i in range(4)),
                  'identityWindowBase':0,'dma_burst_bytes':4096,
                  'dma_read_max_inflight':16,'dma_read_retry_ticks':1000000,
                  'dma_read_max_retries':2,'local_access_clock':'1GHz',
                  # Explicit hybrid GM transport assumption, using the target
                  # C++ C-buffer rate; upstream GM itself has no SRAM rate model.
                  'local_access_bytes_per_cycle':256,'local_access_base_latency_cycles':2,
                  'local_access_read_ports':1,'local_access_write_ports':1,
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
    a=c.setSubComponent('tile_unit','golem.TileUnitArray',w)
    a.addParams({'verbose':0,'core_id':w,'clock':'1GHz','numTileUnits':64,
                 'cusPerTileUnit':64,'matrixBroadcastMaxFanout':64,'tuKCapacity':64,
                 'inputOperandSize':4,'outputOperandSize':4,'modeledComputeCycles':64,'functionalCompute':1})
    t=c.setSubComponent('tile_engine','golem.TileEngineLocal',w)
    t.addParams({'verbose':0,'dtype_is_float':1,'output_mode':'fusion','c_buffer_bytes':LTCM_LAYOUT['te_partial_c_sram']['bytes'],
                 'c_buffer_read_bytes_per_cycle':64,'c_buffer_write_bytes_per_cycle':64})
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

(path/'resolved_network.json').write_text(json.dumps(dict(mesh=[width,6],link_bw=bw,
    xbar_bw=xbar_bw,gm_link_bw=gm_bw,hbm_nic_bw=hbm_nic_bw,
    hbm_nodes=4,hbm_node_bytes=node_bytes,backend='ramulator2',hbm_config='hbm2e_2500.yaml',
    timebase='1ps',accelerator_clock='1GHz',ticks_per_cycle=1000,
    control='manager_dispatch_and_completion_over_production_GlobalMemory_NoC',
    mapping='4KiB_round_robin_pages_fixed_across_prefill_decode'),indent=2)+'\n')
