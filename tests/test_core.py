import json
from pathlib import Path
import numpy as np
import pytest
import torch
from davg.kernels import load
from davg.metrics import compare, metrics
from davg.dataset import validate


def test_locked_head_and_grid():
    k=load(); torch.manual_seed(42)
    head=k.Domain07cAttention(2560)
    assert sum(p.numel() for p in head.parameters())==838529
    # Test both source branches, normalized distribution and padding exclusion.
    bounds=k.align06b_cell_bounds(32,32,(.25,0.,.5,1.),'cpu')
    x=torch.randn(1024,2048); q=torch.randn(12,2560)
    _,logp=head(x,bounds,q); w=logp.exp()
    assert torch.isclose(w.sum(),torch.tensor(1.))
    assert not w[k.align06b_mass(bounds)==0].any()
    target=k.align06b_mass(bounds,[.2,.3,.4,.6]); target=target/target.sum()
    loss=-(logp[target>0]*target[target>0]).sum(); loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())
    point,box=k.align06b_attention_box(w,bounds)
    assert len(point)==2 and k.valid_box(box)


def test_native_transfer():
    k=load(); window=(.25,0.,.5,1.)
    bounds=k.align06b_cell_bounds(32,32,window,'cpu'); weights=k.align06b_mass(bounds); weights=weights/weights.sum()
    image={'pre':torch.zeros(32,32,1152,dtype=torch.bfloat16),'content':window}
    from types import SimpleNamespace
    store=SimpleNamespace(get=lambda _:image)
    public={'qa_id':'a','image_id':'b'}; traces={'a':dict(image_id='b',attention=weights.reshape(32,32).tolist(),image_content=window)}
    head=k.Domain07cTransferHead([public],traces,store)
    w,lp=head(None,bounds,None)
    assert torch.allclose(w,weights) and head.remaining==0


def fake(qa,patient,correct,iou):
    return dict(qa_id=qa,patient_id=patient,image_id=qa,target='fracture',gold_bbox=[.1,.1,.2,.2],
        labels=['fracture'] if correct else None,correct=correct,iou=iou,point_hit=correct,joint=correct,
        joint_iou50=correct and iou>=.5,point=[.15,.15],parse_error=None)


def test_bootstrap_matched():
    a=[fake('1','1',True,.6),fake('2','1',True,.6),fake('3','2',True,.6)]
    b=[fake('1','1',False,.3),fake('2','1',False,.3),fake('3','2',False,.3)]
    result=compare([(a,b)]*3,'joint_iou50',200)
    assert result['delta']==1.0 and result['ci95']==[1.0,1.0] and result['patients']==2
    assert metrics(a)['macro_f1']==1.
    with pytest.raises(ValueError): compare([(a,b[:2])],'joint_iou50')


def test_v1_reference():
    root=Path(__file__).resolve().parents[1]/'data'/'v1'
    from davg.io import lines
    one,two=lines(root/'L1.jsonl'),lines(root/'L2.jsonl')
    assert len(one)==2121 and len(two)==514
    validate(one+two,json.loads((root/'patient_splits.json').read_text()))
