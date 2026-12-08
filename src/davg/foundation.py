"""Fit a shared DirectF2 and A1 foundation from pinned pretrained weights."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
import torch
from tqdm.auto import tqdm
from .io import sha, digest, save_json, git_commit
from .kernels import load, REFERENCE_SHA
from .features import prepare
from .model import DAVG
from .train import load_split, subset


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for opt in ('dataset','archive','run','cache','local','config'): p.add_argument('--'+opt,required=True)
    p.add_argument('--smoke',action='store_true'); a=p.parse_args()
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8 or not torch.cuda.is_bf16_supported(): raise RuntimeError('Native BF16 CUDA required')
    import transformers
    k=load(); dataset=Path(a.dataset); manifest=json.loads((dataset/'manifest.json').read_text()); cfg=json.loads(Path(a.config).read_text())
    if a.smoke and cfg.get('mode') == 'main':
        cfg = dict(cfg, mode='smoke', arms=['G4'], grounding_seeds=[42])
    if cfg.get('mode') != ('smoke' if a.smoke else 'main') or cfg.get('initialization') != 'fresh_foundation':
        raise ValueError('Choose the matching fresh foundation configuration')
    root=Path(a.run); root.mkdir(parents=True,exist_ok=True)
    train=subset(load_split(dataset,manifest,'train'),cfg['training_cap_per_finding'],a.smoke)
    validation=subset(load_split(dataset,manifest,'validation'),0,a.smoke)
    print(f'Foundation roster: {len(train)} train QA, {len(validation)} validation QA', flush=True)
    protocol=dict(kind='main_study_foundation',kernel=REFERENCE_SHA,git_commit=git_commit(),dataset_sha256=sha(dataset/'manifest.json'),
        train_ids=digest([r['public']['qa_id'] for r in train]),validation_ids=digest([r['public']['qa_id'] for r in validation]),
        code={f.name: sha(f) for f in Path(__file__).parent.glob('*.py')},
        smoke=a.smoke,torch=str(torch.__version__),transformers=transformers.__version__,gpu=torch.cuda.get_device_name(0),
        microbatch=1,seed=42,cap=cfg['training_cap_per_finding'],models=k.PROBE07_MODELS)
    lock=root/'foundation_protocol.json'
    if lock.exists() and digest(json.loads(lock.read_text()))!=digest(protocol): raise ValueError('Foundation protocol differs')
    save_json(lock,protocol)
    transformers.set_seed(42)
    model,processor=k.ao_loader(*k.PROBE07_MODELS['medgemma'],os.getenv('HF_TOKEN'))
    model.requires_grad_(False).eval()
    stores,layout,inventory=prepare(train+validation,a.archive,a.local,a.cache,['medgemma'],model,processor)
    replay = manifest.get('raw_replay')
    if replay and replay['archive_fingerprint'] != inventory['medgemma']['spec']['archive']:
        raise ValueError('Source archive differs from the verified raw reconstruction')
    save_json(root/'feature_inventory.json',inventory)
    wrapper=DAVG(model,processor,stores,layout)
    # The 07B lineage trains LoRA, direct alignment and F2 on train/validation only.
    # Microbatch=1, accumulation=8 in the archived foundation schedule.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    try:
        weights,refs=k.local07b_fit_foundation(wrapper.vlm,wrapper.width,train,validation,'smoke' if a.smoke else 'all',42,1,
            root/'foundation',protocol,tqdm,transformers.set_seed)
        transformers.set_seed(42)
        wrapper.set_foundation(weights['DirectF2'])
        wrapper.fusion.adapter.requires_grad_(True)
        joint=SimpleNamespace(fusion=wrapper.fusion,head=wrapper.foundation.head)
        settings=dict(seed=42,lr=5e-5,microbatch=1,accumulation=8,checkpoint_steps=32)
        schedule=k.adapt07b1_schedule(train,42,1 if a.smoke else 2)
        k.adapt07b1_train(wrapper.vlm,joint,train,validation,schedule,settings,cfg['max_new_tokens'],cfg['evaluation_batch'],root/'A1',protocol,tqdm)
    finally:
        model.gradient_checkpointing_disable()
    paths={'DirectF2':root/'foundation'/'DirectF2'/'best.pt','A1':root/'A1'/'best.pt','V0':root/'foundation'/'V0'/'best.pt'}
    receipt=dict(protocol=protocol,checkpoints={n:{'path':str(f),'sha256':sha(f)} for n,f in paths.items()})
    save_json(root/'foundation_receipt.json',receipt)
    cfg['initialization'] = 'fresh_foundation'
    cfg['mode'] = 'smoke' if a.smoke else 'main'
    cfg['anchor_sha256'] = {name: receipt['checkpoints'][name]['sha256'] for name in ('DirectF2', 'A1')}
    cfg['foundation_receipt_sha256'] = sha(root / 'foundation_receipt.json')
    save_json(root / 'training_config.json', cfg)
    print('Foundation completed:',root,flush=True)

if __name__=='__main__': main()
