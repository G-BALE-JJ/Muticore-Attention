import os
import sst

sst.setProgramOption('timebase','1ps')
dma_landing = int(os.environ.get('LTCM_TEST_DMA_LANDING', '0'))
d = sst.Component('fragmentation', 'ltcmtest.Fragmentation')
d.addParam('dma_credit', int(os.environ.get('LTCM_TEST_DMA_CREDIT', '0')))
d.addParam('dma_landing', dma_landing)
geometry_segments = int(os.environ.get('LTCM_TEST_GEOMETRY_SEGMENTS', '0'))
d.addParam('geometry_segments', geometry_segments)
allocator = d.setSubComponent('allocator','golem.LTCMManager')
rtl_events = os.environ.get('LTCM_TEST_RTL_EVENTS')
if rtl_events:
    d.addParams({'rtl_events': rtl_events, 'rtl_free_trace': os.environ['LTCM_TEST_RTL_FREE_TRACE']})
    allocator.addParams({'rtl_timing': 1,
                         'max_segments': int(os.environ['LTCM_TEST_GEOMETRY_SEGMENTS'])})
if geometry_segments:
    allocator.addParams({
        'max_segments': geometry_segments,
        'page_bytes': int(os.environ.get('LTCM_TEST_PAGE_BYTES', '4096')),
        'directory_entries': int(os.environ.get('LTCM_TEST_DIRECTORY_ENTRIES', '64')),
        'length_encoding': os.environ.get('LTCM_TEST_LENGTH_ENCODING', 'bytes'),
    })
gm = d.setSubComponent('memory','golem.LTCM')
gm.addParams({'size':2097152,'src_id':0,'verbose':0,'num_vns':3,
              'local_access_max_request_bytes':4096,'local_access_bytes_per_cycle':256})
if dma_landing:
    gm.addParams({'local_access_base_latency_cycles': 200, 'local_access_queue_depth': 1,
                  'dma_burst_bytes': 4096, 'dma_read_max_inflight': 2,
                  'dma_read_retry_ticks': 4096, 'memoryRouters': '1', 'identityWindowBase': 0})
nic = gm.setSubComponent('networkIF','merlin.linkcontrol')
nic.addParams({'link_bw':'256GB/s','input_buf_size':'8KiB','output_buf_size':'8KiB'})
router=sst.Component('router','merlin.hr_router')
router.addParams({'id':0,'num_ports':1 + dma_landing,'link_bw':'256GB/s','xbar_bw':'512GB/s',
                  'flit_size':'72B','input_buf_size':'8KiB','output_buf_size':'8KiB','num_vns':3})
router.setSubComponent('topology','merlin.singlerouter')
link=sst.Link('local')
link.connect((nic,'rtr_port','1ns'),(router,'port0','1ns'))

if dma_landing:
    end = (1 << 20) - 1
    directory = sst.Component('dirctrl_0', 'memHierarchy.DirectoryController')
    directory.addParams({'coherence_protocol': 'MESI', 'addr_range_start': 0, 'addr_range_end': end})
    high = directory.setSubComponent('highlink', 'memHierarchy.MemNIC')
    high.addParams({'group': 100, 'sources': '1', 'network_bw': '256GB/s', 'num_vns': 3,
                    'network_input_buffer_size': '8KiB', 'network_output_buffer_size': '8KiB',
                    'golem_dma_response_vn': 1, 'golem_dma_write_response_vn': 2})
    low = directory.setSubComponent('lowlink', 'memHierarchy.MemLink')
    memory = sst.Component('memory', 'memHierarchy.MemController')
    memory.addParams({'clock': '1GHz', 'addr_range_start': 0, 'addr_range_end': end})
    mem_link = memory.setSubComponent('highlink', 'memHierarchy.MemLink')
    backend = memory.setSubComponent('backend', 'memHierarchy.simpleMem')
    backend.addParams({'mem_size': '1MiB', 'access_time': '10ns'})
    sst.Link('network_memory').connect((high, 'port', '1ns'), (router, 'port1', '1ns'))
    sst.Link('directory_memory').connect((low, 'port', '1ns'), (mem_link, 'port', '1ns'))
