import os
import sst

sst.setProgramOption('timebase','1ps')
d = sst.Component('fragmentation', 'ltcmtest.Fragmentation')
d.addParam('dma_credit', int(os.environ.get('LTCM_TEST_DMA_CREDIT', '0')))
d.setSubComponent('allocator','golem.LTCMManager')
gm = d.setSubComponent('memory','golem.LTCM')
gm.addParams({'size':2097152,'src_id':0,'verbose':0,'num_vns':3,
              'local_access_max_request_bytes':4096,'local_access_bytes_per_cycle':256})
nic = gm.setSubComponent('networkIF','merlin.linkcontrol')
nic.addParams({'link_bw':'256GB/s','input_buf_size':'8KiB','output_buf_size':'8KiB'})
router=sst.Component('router','merlin.hr_router')
router.addParams({'id':0,'num_ports':1,'link_bw':'256GB/s','xbar_bw':'512GB/s',
                  'flit_size':'72B','input_buf_size':'8KiB','output_buf_size':'8KiB'})
router.setSubComponent('topology','merlin.singlerouter')
link=sst.Link('local')
link.connect((nic,'rtr_port','1ns'),(router,'port0','1ns'))
