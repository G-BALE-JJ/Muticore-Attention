import os
import json
import sst
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from architecture import TE_PARAMS, SFU_PARAMS, LTCM_LAYOUT
sst.setProgramOption('timebase', '1ps')
c = sst.Component('request0', 'hybrid.Driver')
count = int(os.environ['HYBRID_MANAGERS'])
config=json.loads((Path(os.environ['HYBRID_PROGRAM']).parent/'manifest.json').read_text())['config']
c.addParams({'attention_task_completion':int(config.get('attention_task_completion',False)), 'attention_q_reuse':int(config.get('attention_q_reuse',False)), 'attention_packed_local':int(config.get('attention_packed_local',False)), 'attention_kv_cache':int(config.get('attention_kv_cache',False)), 'attention_kv_prefetch':int(config.get('attention_kv_prefetch',False)), 'attention_deep':int(config.get('attention_deep',False)), 'attention_concurrent':int(config.get('attention_concurrent',False)), 'optimized_dataflow':int(config.get('optimized_dataflow',False)), 'dataflow_dir':str(Path(os.environ['HYBRID_PROGRAM']).parent)})
c.addParams({'managers': count, 'program': os.environ['HYBRID_PROGRAM'],
             'output': os.environ['HYBRID_OUTPUT'], 'trace': os.environ['HYBRID_TRACE'], 'events': os.environ['HYBRID_EVENTS'], 'hbm_node_bytes':config.get('hbm_node_mib',128)<<20,'max_cycles':config.get('max_cycles',100000000)})
for worker in range(count * 4):
    a = c.setSubComponent('tile_unit', 'golem.TileUnitArray', worker)
    a.addParams({'verbose': 0, 'core_id': worker, 'clock': '1GHz', 'numTileUnits': 64,
                 'cusPerTileUnit': 64, 'matrixBroadcastMaxFanout': 64, 'tuKCapacity': 64, 'inputOperandSize': 4,
                 'outputOperandSize': 4, 'modeledComputeCycles': 64, 'functionalCompute': 1})
    t = c.setSubComponent('tile_engine', 'golem.TileEngineLocal', worker)
    t.addParams({'verbose': 0, 'dtype_is_float': 1, 'output_mode': 'fusion',
                 'c_buffer_bytes': LTCM_LAYOUT['te_partial_c_sram']['bytes'], 'c_buffer_read_bytes_per_cycle': 64,
                 'c_buffer_write_bytes_per_cycle': 64})
    t.addParams(TE_PARAMS)
    c.setSubComponent('ltcm_interface', 'hybrid.LTCMInterface', worker)
    s = c.setSubComponent('sfu', 'golem.SFU', worker)
    s.addParams({'verbose': 0, 'core_id': worker, 'active_worker_cores': count * 4,
                 'internal_precision': 'fp16', 'nonlinear_backend': 'lut', 'norm_reduction': 'tree'})

    s.addParams(SFU_PARAMS)
