"""QA-level metrics, patient-cluster bootstrap and stratified reports."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from .io import lines, save_json


def metrics(rows):
    if not rows: return {'qa':0}
    avg=lambda xs: float(np.mean(xs)) if xs else None
    labels=sorted({r['target'] for r in rows})
    f1=[]
    for label in labels:
        tp=sum(r['target']==label and r.get('labels')==[label] for r in rows)
        fp=sum(r['target']!=label and r.get('labels')==[label] for r in rows)
        fn=sum(r['target']==label and r.get('labels')!=[label] for r in rows)
        f1.append(2*tp/(2*tp+fp+fn))
    groups=defaultdict(list)
    for r in rows: groups[r['image_id']].append(r)
    # Separate strict distinct-target, distinct-finding multi-question groups;
    # expanded D5 contains many images with repeated labels and reused ROI.
    pairs=[g for g in groups.values() if len(g)>1 and len({tuple(r['gold_bbox']) for r in g})==len(g)]
    distinct=[g for g in pairs if len({r['target'] for r in g})==len(g)]
    def paired(gs):
        return dict(images=len(gs),region_switching=avg([all(r['point_hit'] for r in g) and all(r.get('point') is not None for r in g) and len({tuple(r['point']) for r in g})==len(g) for g in gs]),
            paired_joint=avg([all(r['joint'] for r in g) for g in gs]),paired_joint_iou50=avg([all(r['joint_iou50'] for r in g) for g in gs]))
    return dict(qa=len(rows),images=len(groups),patients=len({r['patient_id'] for r in rows}),
        answer_accuracy=avg([r['correct'] for r in rows]),macro_f1=avg(f1),macro_f1_labels=labels,
        parse_rate=avg([r.get('parse_error') is None for r in rows]),
        mean_iou=avg([r['iou'] or 0. for r in rows]),recall_iou50=avg([(r['iou'] or 0.)>=.5 for r in rows]),
        joint_iou50=avg([bool(r['joint_iou50']) for r in rows]),pointing=avg([bool(r['point_hit']) for r in rows]),
        joint=avg([bool(r['joint']) for r in rows]),nonfracture_accuracy=avg([r['correct'] for r in rows if r['target']!='fracture']),
        multi_question=paired(pairs),distinct_finding_multi_question=paired(distinct))


def report(rows):
    groups=defaultdict(list)
    for r in rows:
        groups['all'].append(r); groups[r['level']].append(r)
        groups['finding:'+r['target']].append(r)
        if r['benchmark_test']: groups['V1_test'].append(r)
        else: groups['expanded_QA'].append(r)
        if not r['previously_used_confirmed']: groups['no_documented_prior_use'].append(r)
        else: groups['documented_prior_use'].append(r)
    return {key:metrics(value) for key,value in sorted(groups.items())}


def compare(seed_pairs, metric, repeats=2000, seed=42):
    """Patient-level paired bootstrap, average matched seed deltas inside each draw."""
    if not seed_pairs: raise ValueError('No matched seed pairs')
    field={'answer_accuracy':'correct','mean_iou':'iou','joint_iou50':'joint_iou50'}[metric]
    tables=[]; expected=None
    for left,right in seed_pairs:
        a,b=({r['qa_id']:r for r in x} for x in (left,right))
        if not a or len(a)!=len(left) or len(b)!=len(right) or set(a)!=set(b): raise ValueError('QA IDs differ')
        identity={q:(a[q]['patient_id'],a[q]['target'],a[q]['gold_bbox']) for q in a}
        if any(identity[q]!=(b[q]['patient_id'],b[q]['target'],b[q]['gold_bbox']) for q in a): raise ValueError('Paired gold differs')
        if expected is not None and expected!=identity: raise ValueError('Different seed cohorts')
        expected=identity
        d=defaultdict(list)
        for q in a: d[a[q]['patient_id']].append(float(a[q][field] or 0)-float(b[q][field] or 0))
        tables.append((np.array([sum(d[p]) for p in sorted(d)]),np.array([len(d[p]) for p in sorted(d)])))
    sums=np.stack([v[0] for v in tables]).mean(axis=0); counts=tables[0][1]
    rng=np.random.default_rng(seed); values=[]
    for _ in range(repeats):
        draw=rng.integers(len(counts),size=len(counts)); values.append(float(sums[draw].sum()/counts[draw].sum()))
    low,high=np.percentile(values,[2.5,97.5])
    return dict(metric=metric,delta=float(sums.sum()/counts.sum()),ci95=[float(low),float(high)],patients=len(counts),seeds=len(tables),repeats=repeats)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--run',required=True); p.add_argument('--repeats',type=int,default=2000)
    a=p.parse_args(); root=Path(a.run); files=sorted(root.glob('conditions/*/predictions.jsonl'))
    if not files: raise FileNotFoundError('No evaluation predictions')
    from .io import sha
    table={}
    for f in files:
        import json
        receipt=json.loads((f.parent/'evaluation_receipt.json').read_text())
        if receipt['predictions_sha256']!=sha(f): raise ValueError(f'Prediction seal failed: {f}')
        table[f.parent.name]=lines(f)
    contrasts=[]
    for reference in ('G1','G5'):
        seeds=sorted(name.split('_')[1] for name in table if name.startswith('G4_') and reference+'_'+name.split('_')[1] in table)
        if not seeds: continue
        for group in ('all','L1','L2','no_documented_prior_use'):
            def select(rows): return [r for r in rows if group=='all' or r['level']==group or (group=='no_documented_prior_use' and not r['previously_used_confirmed'])]
            pairs=[(select(table['G4_'+s]),select(table[reference+'_'+s])) for s in seeds]
            if not pairs[0][0]: continue
            for metric in ('answer_accuracy','mean_iou','joint_iou50'):
                contrasts.append({'contrast':'G4-'+reference,'group':group,**compare(pairs,metric,a.repeats)})
    save_json(root/'report.json',{'conditions':{name:report(rows) for name,rows in table.items()},'contrasts':contrasts,
        'warning':'Exploratory paired intervals conditional on evaluated seeds; no multiple-testing adjustment.'})
    print(root/'report.json')

if __name__=='__main__': main()
