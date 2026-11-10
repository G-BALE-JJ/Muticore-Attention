"""Exercise >65535 token embedding and greedy output through real HBM."""
import json
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiment'))
from program import Program
from run import run_prepared
from audit_architecture import audit
p=Program(vocab=70001,hbm_node_mib=2048)
inp=p.allocate(1,1,'input_token',elem=4)
p.array(inp).view('<u4')[0,0]=70000;p.array(inp,p.initial).view('<u4')[0,0]=70000
weights=np.zeros((70001,2));weights[70000]=[.5,-.25]
emb=p.allocate(70001,2,'embedding',weights);out=p.allocate(1,2,'output_embedding')
f=p.fields(inp,emb,out);f.update({8:2,9:70001,32:4})
p.batch(5,[(0,(),f)],lambda:p.array(out).__setitem__(slice(None),[[.5,-.25]]))
logits=np.zeros((1,70001));logits[0,70000]=2
logit=p.allocate(1,70001,'logits',logits);token=p.allocate(1,1,'output_token',elem=4)
f=p.fields(logit,None,token);f.update({8:70001,32:4})
p.batch(6,[(0,(),f)],lambda:p.array(token).view('<u4').__setitem__((0,0),70000))
def validate(path):
    assert (path/'output.bin').read_bytes()==(path/'golden.bin').read_bytes()
    result=dict(passed=True,embedding_input_token=70000,greedy_output_token=70000,token_bytes=4,architecture_audit=audit(path)['status'])
    (path/'validation.json').write_text(json.dumps(result,indent=2)+'\n');return result
print(run_prepared(p,Path(__file__).resolve().parent/'token32_boundary','real',validate))
