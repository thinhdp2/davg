"""Fit and separately evaluate the locked DA-VG architecture on Colab GPU."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import os
import random
import sys
import time
import torch
from tqdm.auto import tqdm
from .io import sha, digest, lines, save_json, save_lines, git_commit
from .kernels import load, REFERENCE_SHA
from .features import prepare
from .model import DAVG
from .training import fit_fusion
from .metrics import report


SMOKE_QA_LIMITS = {
    'train': {'L1': 256, 'L2': 32},
    'validation': {'L1': 32, 'L2': 16},
}


def subset(rows, cap, smoke):
    if smoke and rows:
        limits = SMOKE_QA_LIMITS[rows[0]['public']['split']]
        buckets = defaultdict(list)
        for row in rows:
            buckets[row['public']['level']].append(row)
        rng = random.Random(42)
        return [
            row
            for level, limit in limits.items()
            for row in rng.sample(buckets[level], min(limit, len(buckets[level])))
        ]
    # Class-based sampling for the full run is used only on the training split.
    if not cap: return rows
    buckets=defaultdict(list)
    for r in rows: buckets[r['gold']['answer_class']].append(r)
    rng=random.Random(42)
    chosen=set()
    for label,group in sorted(buckets.items()):
        ids=[r['public']['qa_id'] for r in group]; rng.shuffle(ids); chosen.update(ids[:cap])
    return [r for r in rows if r['public']['qa_id'] in chosen]


def load_split(folder, manifest, split):
    file=folder/f'{split}.jsonl'
    if sha(file)!=manifest['files'][file.name]: raise ValueError(f'Dataset checksum changed: {split}')
    rows=lines(file)
    if any(r['public']['split']!=split for r in rows): raise ValueError('Split mismatch')
    return rows


def verify_foundation(config, receipt_path, dataset, anchors, smoke):
    mode = 'smoke' if smoke else 'main'
    if config.get('initialization') != 'fresh_foundation' or config.get('mode') != mode:
        raise ValueError(f'Expected a fresh foundation configuration for {mode}')
    if sha(receipt_path) != config['foundation_receipt_sha256']:
        raise ValueError('Foundation receipt checksum mismatch')
    receipt = json.loads(Path(receipt_path).read_text())
    protocol = receipt['protocol']
    expected = {'kind': 'main_study_foundation', 'smoke': smoke,
                'kernel': REFERENCE_SHA, 'dataset_sha256': sha(dataset / 'manifest.json'),
                'cap': config['training_cap_per_finding']}
    if any(protocol.get(key) != value for key, value in expected.items()):
        raise ValueError('Foundation belongs to another training protocol')
    for name, path in anchors.items():
        checksum = sha(path)
        if checksum != config['anchor_sha256'][name] or checksum != receipt['checkpoints'][name]['sha256']:
            raise ValueError(f'Foundation checkpoint checksum mismatch for {name}')
    return protocol


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for opt in ('dataset','archive','run','cache','local','config'): p.add_argument('--'+opt,required=True)
    p.add_argument('--direct-f2',required=True,help='07B foundation/DirectF2/best.pt'); p.add_argument('--a1',required=True,help='07B.1 training/A1/best.pt')
    p.add_argument('--foundation-receipt',required=True,help='Fresh foundation receipt'); p.add_argument('--stage',choices=['fit','evaluate'],default='fit'); p.add_argument('--smoke',action='store_true')
    p.add_argument('--arm',choices=['G1','G4','G5'],help='Execute one condition of the locked matrix'); p.add_argument('--seed',type=int,choices=[42,43,44])
    args=p.parse_args()
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8 or not torch.cuda.is_bf16_supported(): raise RuntimeError('Native BF16 CUDA required (L4/A100 recommended).')
    if args.smoke and args.stage=='evaluate': raise ValueError('Smoke does not read test')
    import transformers
    k=load(); cfg=json.loads(Path(args.config).read_text()); run=Path(args.run); run.mkdir(parents=True,exist_ok=True)
    if not 1<=cfg['fusion']['microbatch']<=cfg['fusion']['effective_batch']: raise ValueError('Invalid batch')
    dataset=Path(args.dataset); manifest=json.loads((dataset/'manifest.json').read_text())
    anchors={'DirectF2':Path(args.direct_f2),'A1':Path(args.a1)}
    foundation_protocol = verify_foundation(cfg, args.foundation_receipt, dataset, anchors, args.smoke)
    commit=git_commit()
    code={str(f.relative_to(Path(__file__).parent)):sha(f) for f in sorted(Path(__file__).parent.rglob('*.py'))}
    protocol=dict(config=cfg,dataset_sha256=sha(dataset/'manifest.json'),kernel=REFERENCE_SHA,code=code,git_commit=commit,smoke=args.smoke,
                  torch=str(torch.__version__),transformers=transformers.__version__,gpu=torch.cuda.get_device_name(0),models=k.PROBE07_MODELS)
    lock=run/'protocol.json'
    if lock.exists() and digest(json.loads(lock.read_text()))!=digest(protocol): raise ValueError('Run protocol changed; select a new run directory')
    if args.stage=='evaluate' and not lock.exists(): raise ValueError('No trained run')
    arms=[args.arm] if args.arm else cfg['arms']; seeds=[args.seed] if args.seed is not None else cfg['grounding_seeds']
    if any(a not in cfg['arms'] for a in arms) or any(s not in cfg['grounding_seeds'] for s in seeds): raise ValueError('Condition not in locked config')
    if args.stage=='fit':
        train=subset(load_split(dataset,manifest,'train'),cfg['training_cap_per_finding'],args.smoke)
        validation=subset(load_split(dataset,manifest,'validation'),0,args.smoke)
        rows=train+validation
        if {r['gold']['patient_id'] for r in train}&{r['gold']['patient_id'] for r in validation}: raise ValueError('Patient overlap')
        roster = {
            'qa_ids': [row['public']['qa_id'] for row in train],
            'validation_ids': [row['public']['qa_id'] for row in validation],
        }
        if args.smoke and (
            foundation_protocol.get('train_ids') != digest(roster['qa_ids'])
            or foundation_protocol.get('validation_ids') != digest(roster['validation_ids'])
        ):
            raise ValueError('Smoke foundation and fit rosters differ. Train a fresh foundation in a new smoke run directory.')
    else:
        rows=load_split(dataset,manifest,'test')
        for arm in arms:
            for seed in seeds:
                directory=run/'conditions'/f'{arm}_{seed}'
                if not (directory/'fit_receipt.json').exists(): raise FileNotFoundError(f'Untrained condition: {directory}')
    save_json(lock,protocol)
    if args.stage=='fit':
        save_json(run/'train_roster.json', roster)
        print(f'Fit roster: {len(train)} train QA, {len(validation)} validation QA', flush=True)
    # No test records are loaded during fit. Frozen feature extraction uses only stage images.
    transformers.set_seed(42)
    name,rev=k.PROBE07_MODELS['medgemma']; model,processor=k.ao_loader(name,rev,os.getenv('HF_TOKEN'))
    model.requires_grad_(False).eval()
    backends=['medgemma']+sorted({b for a in arms for b in k.DOMAIN07C_ARMS[a] if b!='medgemma'})
    stores,layout,inventory=prepare(rows,args.archive,args.local,args.cache,backends,model,processor)
    source_fingerprint=inventory['medgemma']['spec']['archive']
    if manifest.get('raw_replay') and manifest['raw_replay']['archive_fingerprint']!=source_fingerprint:
        raise ValueError('Source archive differs from raw dataset replay')
    source_lock=run/'archive_identity.json'
    if source_lock.exists() and json.loads(source_lock.read_text())['archive']!=source_fingerprint:
        raise ValueError('Source archive changed during experiment')
    save_json(source_lock,{'archive':source_fingerprint})
    save_json(run/f'feature_inventory_{args.stage}_{"-".join(arms)}.json',inventory)
    direct=torch.load(anchors['DirectF2'],weights_only=True,map_location='cpu')['weights']
    a1=torch.load(anchors['A1'],weights_only=True,map_location='cpu')['weights']
    wrapper=DAVG(model,processor,stores,layout,direct,a1)
    del direct,a1
    for arm in arms:
        for seed in seeds:
            directory=run/'conditions'/f'{arm}_{seed}'; directory.mkdir(parents=True,exist_ok=True)
            transformers.set_seed(seed); head=wrapper.grounding_head(); shadow=wrapper.shadow(arm)
            gpath=directory/'grounding'/'best.pt'; fpath=directory/'fusion'/'best.pt'
            if args.stage=='fit':
                options=dict(cfg['grounding'],seed=seed,experiment=digest([protocol,arm,seed,sha(run/'train_roster.json')]))
                if args.smoke: options['epochs']=1
                fitted=k.align06c_train_head(shadow,head,train,validation,options,gpath.parent,tqdm)
                head.requires_grad_(False).eval()
                traces={r['public']['qa_id']:wrapper.trace(shadow,head,r['public']) for r in tqdm(rows,desc='Predicted grounding maps')}
                fusion_config=dict(cfg['fusion'],experiment=digest([protocol,arm,seed,sha(gpath),sha(run/'train_roster.json')]))
                if args.smoke: fusion_config['epochs']=1
                fit_fusion(wrapper,train,validation,traces,fpath.parent,fusion_config)
                save_json(directory/'fit_receipt.json',dict(protocol=digest(protocol),grounding_sha256=sha(gpath),fusion_sha256=sha(fpath),
                    selected_grounding_epoch=fitted['selected_epoch'],train_qa=len(train),validation_qa=len(validation)))
                if args.smoke:
                    head.load_state_dict(torch.load(gpath, weights_only=True, map_location='cpu')['head'])
                    wrapper.restore_fusion(torch.load(fpath, weights_only=True, map_location='cpu')['weights'])
                    public = [r['public'] for r in validation[:2]]
                    restored = {q['qa_id']: wrapper.trace(shadow, head, q) for q in public}
                    pred = wrapper.predict(public, restored, cfg['max_new_tokens'])
                    if len(pred) != len(public) or any(not k.valid_box(r['bbox']) or not r['raw'].strip() for r in pred):
                        raise ValueError('Smoke validation requires a valid region and generated answer for each question')
                    save_json(directory/'smoke_runtime.json', dict(peak_gpu_bytes=torch.cuda.max_memory_allocated(), gpu=torch.cuda.get_device_name()))
                    save_json(directory/'smoke_predictions.json',pred)
            else:
                receipt=json.loads((directory/'fit_receipt.json').read_text())
                if receipt['protocol']!=digest(protocol) or receipt['grounding_sha256']!=sha(gpath) or receipt['fusion_sha256']!=sha(fpath): raise ValueError('Fit receipt changed')
                head.load_state_dict(torch.load(gpath,weights_only=True,map_location='cpu')['head']); head.requires_grad_(False).eval()
                wrapper.restore_fusion(torch.load(fpath,weights_only=True,map_location='cpu')['weights']); wrapper.freeze(False)
                start=time.monotonic(); out=[]
                # Use exact source answer parser and bbox scoring after prediction.
                def predict(batch):
                    public=[r['public'] for r in batch]
                    traces={r['qa_id']:wrapper.trace(shadow,head,r) for r in public}
                    raw=wrapper.predict(public,traces,cfg['max_new_tokens'])
                    return [dict(p,attention=traces[q['qa_id']]['attention'],image_content=traces[q['qa_id']]['image_content']) for q,p in zip(public,raw,strict=True)]
                pred=k.align06c_eval(rows,predict,cfg['evaluation_batch'],directory/'sealed_predictions.jsonl',[digest(protocol),receipt],tqdm)
                lookup={r['public']['qa_id']:r for r in rows}
                for rec in pred:
                    row=lookup[rec['qa_id']]; out.append(rec|{'level':row['public']['level'],**row['provenance']})
                save_lines(directory/'predictions.jsonl',out)
                save_json(directory/'evaluation_receipt.json',dict(predictions_sha256=sha(directory/'predictions.jsonl'),fit_receipt=receipt,qa=len(out),wall_seconds=time.monotonic()-start))
                save_json(directory/'metrics.json',report(out))
            del head,shadow
            if args.stage=='fit': del traces
            torch.cuda.empty_cache()
            print(f'Completed {arm}_{seed}: {args.stage}',flush=True)

if __name__=='__main__': main()
