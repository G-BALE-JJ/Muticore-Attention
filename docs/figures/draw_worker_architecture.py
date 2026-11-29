from pathlib import Path
from xml.etree.ElementTree import Element, SubElement, ElementTree
from html import escape
import ctypes as c
from PIL import ImageFont
OUT=Path(__file__).resolve().parent
mx=Element('mxfile',host='app.diagrams.net',version='24.7.17');di=SubElement(mx,'diagram',id='single-worker',name='Single Worker Architecture');model=SubElement(di,'mxGraphModel',page='1',pageWidth='1600',pageHeight='1160',background='#FFFFFF',grid='1',gridSize='10');root=SubElement(model,'root');SubElement(root,'mxCell',id='0');SubElement(root,'mxCell',id='1',parent='0')
sv=['<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="1160" viewBox="0 0 1600 1160"><defs><linearGradient id="dark" x1="0" y1="0" x2="1" y2="1"><stop stop-color="#F3F5F8"/><stop offset="1" stop-color="#F3F5F8"/></linearGradient><marker id="arrow" markerUnits="userSpaceOnUse" markerWidth="12" markerHeight="12" refX="10" refY="6" orient="auto-start-reverse"><path d="M1,1 L10,6 L1,11 Z" fill="#173B59"/></marker><marker id="ctrl" markerUnits="userSpaceOnUse" markerWidth="12" markerHeight="12" refX="10" refY="6" orient="auto-start-reverse"><path d="M1,1 L10,6 L1,11 Z" fill="#12628C"/></marker></defs><rect width="1600" height="1160" fill="#FFFFFF"/>']
def box(i,x,y,w,h,fill,stroke='#677483',grad=False,dashed=False):
 grad=False
 st=f'rounded=0;fillColor={fill};strokeColor={stroke};strokeWidth=1.5;'+('gradientColor=#F3F5F8;gradientDirection=south;' if grad else '')+('dashed=1;' if dashed else '')
 cell=SubElement(root,'mxCell',id=i,value='',style=st,vertex='1',parent='1');SubElement(cell,'mxGeometry',x=str(x),y=str(y),width=str(w),height=str(h),attrib={'as':'geometry'})
 sv.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="0" fill="{"url(#dark)" if grad else fill}" stroke="{stroke}" stroke-width="1.5"'+(' stroke-dasharray="6 5"' if dashed else '')+'/>')
def text(i,x,y,w,txt,size=17,color='#172638',bold=False,center=False):
 bold=True
 size += 2
 if color != '#FFFFFF': color='#10263F'
 lines=txt.split('\n')
 font_path='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
 while size>14 and max(ImageFont.truetype(font_path,size).getlength(line) for line in lines)>w-4:
  size-=1
 height=len(lines)*(size+8)
 cell=SubElement(root,'mxCell',id=i,value=txt,style=f'text;whiteSpace=wrap;html=0;strokeColor=none;fillColor=none;fontFamily=Arial;fontSize={size};fontColor={color};fontStyle={1 if bold else 0};align={"center" if center else "left"};verticalAlign=top;spacing=0;',vertex='1',parent='1');SubElement(cell,'mxGeometry',x=str(x),y=str(y),width=str(w),height=str(height),attrib={'as':'geometry'})
 for j,line in enumerate(lines):sv.append(f'<text x="{x+w/2 if center else x}" y="{y+size+j*(size+8)}" font-family="DejaVu Sans,Arial,sans-serif" font-size="{size}" font-weight="{700 if bold else 400}" fill="{color}" text-anchor="{"middle" if center else "start"}">{escape(line)}</text>')
def edge(i,pts,ctrl=False,bidir=False,arrow=True):
 col='#12628C' if ctrl else '#173B59';style=f'rounded=0;strokeColor={col};strokeWidth=3;endArrow={"block" if arrow else "none"};endFill=1;endSize=10;jumpStyle=arc;jumpSize=8;'+('dashed=1;' if ctrl else '')+('startArrow=block;startFill=1;startSize=10;' if bidir else '')
 cell=SubElement(root,'mxCell',id=i,style=style,edge='1',parent='1');g=SubElement(cell,'mxGeometry',relative='1',attrib={'as':'geometry'});SubElement(g,'mxPoint',x=str(pts[0][0]),y=str(pts[0][1]),attrib={'as':'sourcePoint'});SubElement(g,'mxPoint',x=str(pts[-1][0]),y=str(pts[-1][1]),attrib={'as':'targetPoint'});
 if len(pts)>2:
  a=SubElement(g,'Array',attrib={'as':'points'})
  for x,y in pts[1:-1]:SubElement(a,'mxPoint',x=str(x),y=str(y))
 points=" ".join(f"{x},{y}" for x,y in pts)
 sv.append(f'<polyline points="{points}" fill="none" stroke="#FFFFFF" stroke-width="6"/>')
 sv.append(f'<polyline points="{points}" fill="none" stroke="{col}" stroke-width="3"'+(f' marker-end="url(#{"ctrl" if ctrl else "arrow"})"' if arrow else '')+(' stroke-dasharray="9 5"' if ctrl else '')+(' marker-start="url(#arrow)"' if bidir else '')+'/>')
# Reference-style hardware layout: all elements use the same draw.io/SVG primitives.
text('title',38,18,1500,'Single-Worker Microarchitecture',29,'#152E4B',True)
text('subtitle',40,58,1480,'Prefill–Decode Hybrid Accelerator   |   LTCM · Tile Engine · native TU array · SFU',16,'#485B6C')
# Flat, paper-style containers.
box('network',35,110,160,710,'#FFFFFF','#303B48')
box('memory',225,110,575,710,'#F1F3F6','#303B48')
box('compute',830,110,735,710,'#FFFFFF','#303B48')
box('sfupanel',35,855,1530,215,'#F1F3F6','#303B48')
text('net-heading',47,125,136,'NoC / NIC',20,'#101C2B',True,True)
text('memory-heading',240,124,545,'Local Tight-Coupled Memory',24,'#101C2B',True,True)
text('compute-heading',845,124,705,'Tile Engine + TU Execution',24,'#101C2B',True,True)
# Network left; no router internals or unsupported CPU.
box('nic',55,180,120,48,'#142F53','#303B48');text('nic-label',60,190,110,'NIC',22,'#FFFFFF',True,True)
text('traffic1',48,270,134,'① Control',18,'#142F53',True,True)
text('control-words',47,311,136,'commands\ndescriptors\ncompletion\ncredits',16,'#172638',center=True)
text('traffic2',48,475,134,'② DMA',18,'#142F53',True,True)
text('data-words',47,516,136,'A / B tiles\nweight reads\nC writeback\nKV transfers',16,'#172638',center=True)
text('noc-out',47,702,136,'to / from\nHBM via NoC',15,'#485B6C',center=True)
# Descriptors shown as fields, not additional payload FIFO.
box('desc',245,175,535,194,'#DAE8D8','#303B48')
text('desc-title',258,185,509,'① Task Descriptor / Command View',20,'#101C2B',True,True)
for k,label in enumerate(['task','mode','A addr','B addr','C addr','…']):
 x=260+k*84
 box('field'+str(k),x,230,84,43,'#FFFFFF','#303B48')
 text('field-text'+str(k),x+2,240,80,label,16,'#142F53',center=True)
text('desc-note',262,292,500,'shape · strides · worker / TU selection',17,'#203C53',center=True)
text('desc-note2',262,327,500,'submit → execute → completed ACK',16,'#203C53',center=True)
# Memory fabric and real storage.
box('mem-fabric',245,404,535,42,'#B1D3CA','#303B48')
text('mem-fabric-t',252,413,521,'Memory Array Interconnect',20,'#101C2B',True,True)
text('bank-port-label',262,785,500,'local operand reads / result writes',15,'#203C53',center=True)
for k,label in enumerate(['Bank 0','Bank 1','…','Bank 7']):
 x=255+k*132
 box('bank'+str(k),x,512,112,70,'#DAE8D8','#303B48')
 text('bank-t'+str(k),x+2,534,108,label,19,'#101C2B',center=True)
 edge('bank-edge'+str(k),[(x+56,446),(x+56,512)],bidir=True)
text('capacity',258,596,509,'GM SRAM: 2 MiB · existing banked local storage',17,'#142F53',True,True)
for k,(head,detail) in enumerate([('Operand regions','A / B staging\nweight windows'),('Resident regions','C / P / FFN tiles\nlocal producer reuse'),('DMA landing','request slots\nACK visibility')]):
 x=245+k*180
 box('region'+str(k),x,647,175,125,'#FFFFFF','#303B48')
 box('region-head'+str(k),x,647,175,34,'#DAE8D8','#303B48')
 text('region-t'+str(k),x+3,653,169,head,16,'#101C2B',True,True)
 text('region-s'+str(k),x+7,701,161,detail,15,'#203C53',center=True)
# Engine controller and scheduling sequence.
box('dma',850,175,695,45,'#ADD3CA','#303B48')
text('dma-text',858,183,679,'② DMA Engine / Request Submit & Completion',20,'#101C2B',True,True)
box('scheduler',850,240,695,204,'#A6CBC2','#303B48')
text('scheduler-t',860,246,675,'Tile Scheduling / Group Control',21,'#101C2B',True,True)
for k,label in enumerate(['①  Decode task / map workload to TU groups','②  Submit DMA / wait for operand readiness','③  Load operand banks / issue ready TUs','④  Collect results / accumulate C / complete']):
 y=280+k*38
 box('stage'+str(k),872,y,651,30,'#FFFFFF','#303B48',dashed=True)
 text('stage-t'+str(k),880,y+3,635,label,16,'#101C2B',center=True)
box('broadcast',850,477,695,42,'#DAE8D8','#303B48')
text('broadcast-t',859,484,677,'③ Operand Broadcast / TU Dispatch',20,'#101C2B',True,True)
for k,label in enumerate(['TU 0','TU 1','TU 2','TU 63']):
 x=866+k*170
 box('tu'+str(k),x,555,150,62,'#B2CEC6','#303B48')
 text('tu-t'+str(k),x+3,563,144,label,20,'#101C2B',True,True)
 text('tu-s'+str(k),x+2,593,146,'operand banks',12,'#172638',center=True)
 edge('load'+str(k),[(x+75,519),(x+75,555)],bidir=True)
 box('mac'+str(k),x,651,150,62,'#B6D2D0','#303B48')
 text('mac-t'+str(k),x+2,658,146,'64 CUs / TU',17,'#101C2B',True,True)
 text('mac-s'+str(k),x+2,686,146,'MAC → reduction',13,'#172638',center=True)
 edge('cu-edge'+str(k),[(x+75,617),(x+75,651)])
text('tuellipsis',1367,627,30,'···',19,'#142F53',center=True)
box('converter',850,747,335,51,'#E2E6ED','#303B48')
text('converter-t',855,753,325,'TE FP32 → FP16 · 32 lanes',16,'#142F53',True,True)
text('converter-s',855,777,325,'2 cycles latency · II = 1',12,'#485B6C',center=True)
box('partial',1210,747,335,51,'#E2E6ED','#303B48')
text('partial-t',1215,753,325,'④ Partial-C SRAM · 64 KiB',16,'#142F53',True,True)
text('partial-s',1215,777,325,'TE-private accumulation / writeback',12,'#485B6C',center=True)
# Connections in dedicated horizontal corridors.
edge('nic-payload',[(115,228),(115,246),(210,246),(210,389),(760,389),(760,404)],bidir=True)
edge('network-desc',[(175,204),(215,204),(215,196),(245,196)],ctrl=True)
edge('desc-sched',[(780,300),(830,300),(872,300)],ctrl=True)
edge('dma-memory',[(850,198),(815,198),(815,414),(780,414)],bidir=True)
edge('fabric-bcast',[(780,436),(805,436),(805,498),(850,498)],bidir=True)
edge('sched-bcast',[(1198,444),(1198,477)],ctrl=True)
for k in range(4):
 edge('result-join'+str(k),[(941+k*170,713),(941+k*170,727)],arrow=False)
edge('result-bus',[(941,727),(1451,727)],arrow=False)
edge('result-store',[(1377,727),(1377,747)])
edge('conv-load',[(1020,747),(1020,737),(840,737),(840,510),(850,510)])
# SFU: separate physical unit with owned SRAM, not a TU feature.
box('sfu-header',55,875,1490,35,'#DCE2E9','#303B48')
text('sfu-t',64,879,1472,'SFU v5 — independent vector / nonlinear execution path',22,'#101C2B',True,True)
blocks=[(55,355,'FP16 vector ALU','32 lanes\nreduction / vector update'),(430,355,'4 special banks','EXP · SiLU · SQRT · RCP\npacked PWL ROM: 88 KiB'),(805,355,'SFU-private SRAM','row: 64 KiB\nstaging: 256 KiB'),(1180,365,'TE conversion interface','SFU requests TE converter\nSoftmax · RMSNorm · SwiGLU')]
for k,(x,w,head,detail) in enumerate(blocks):
 box('sfu'+str(k),x,930,w,115,'#FFFFFF','#303B48')
 box('sfu-head'+str(k),x,930,w,34,'#B9D8CD','#303B48')
 text('sfu-title'+str(k),x+4,935,w-8,head,17,'#101C2B',True,True)
 text('sfu-sub'+str(k),x+6,983,w-12,detail,14,'#203C53',center=True)
edge('sfu-local',[(1035,930),(1035,919),(1580,919),(1580,834),(825,834),(825,425),(780,425)],bidir=True)
edge('sfu-conversion',[(1545,996),(1555,996),(1555,844),(1020,844),(1020,798)],ctrl=True)
text('legend',40,1090,1510,'Solid arrows: operand / memory transfers   |   Dashed arrows: command / control   |   64 native TUs per worker',14,'#34485C')
text('note',40,1122,1510,'LTCM retains separate GM, TE-private and SFU-private memories. Descriptor fields and SRAM regions are schematic views.',13,'#52677B')

ElementTree(mx).write(OUT/'single_worker_architecture.drawio',encoding='utf-8',xml_declaration=True)
sv.append('</svg>');svg=''.join(sv);(OUT/'single_worker_architecture.svg').write_text(svg)
# Render the exact same SVG elements and routes with librsvg + cairo.
r=c.CDLL('librsvg-2.so.2');ca=c.CDLL('libcairo.so.2')
r.rsvg_handle_new_from_data.argtypes=[c.c_char_p,c.c_size_t,c.c_void_p];r.rsvg_handle_new_from_data.restype=c.c_void_p
ca.cairo_image_surface_create.argtypes=[c.c_int,c.c_int,c.c_int];ca.cairo_image_surface_create.restype=c.c_void_p
ca.cairo_create.argtypes=[c.c_void_p];ca.cairo_create.restype=c.c_void_p
r.rsvg_handle_render_cairo.argtypes=[c.c_void_p,c.c_void_p];r.rsvg_handle_render_cairo.restype=c.c_int
ca.cairo_surface_write_to_png.argtypes=[c.c_void_p,c.c_char_p]
b=svg.encode();h=r.rsvg_handle_new_from_data(b,len(b),None);assert h
surface=ca.cairo_image_surface_create(0,1600,1160);ctx=ca.cairo_create(surface);assert r.rsvg_handle_render_cairo(h,ctx)
assert ca.cairo_surface_write_to_png(surface,str(OUT/'single_worker_architecture.png').encode())==0
print(OUT/'single_worker_architecture.drawio')
