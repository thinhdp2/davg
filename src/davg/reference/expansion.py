"""Counterfactuals with a preserved V1 cohort and auditable first-failure counters."""
from collections import Counter, defaultdict
from itertools import chain

import numpy as np


POLICIES = {
    'D0': (),
    'D1': ('uncap_auxiliary',),
    'D2': ('single_roi_eval',),
    'D3': ('repeated_class_targets',),
    'D4': ('full_l2_test_roster',),
    'D5': ('uncap_auxiliary','single_roi_eval','repeated_class_targets','full_l2_test_roster'),
}
SPLITS = ('train','validation','test')


def grid_attempts(image, intersection):
    centers=defaultdict(list)
    for obj in image['objects']:
        x1,y1,x2,y2=obj['bbox']
        x,y=(x1+x2)/2,(y1+y2)/2
        centers[int(5*y),int(5*x)].append((obj,x,y))
    for (row,col), entries in sorted(centers.items()):
        if len(entries)!=1:
            for obj,_,_ in entries:
                yield row,col,obj,'grid_cell_multiple_centers'
            continue
        obj,x,y=entries[0]
        area=intersection(obj['bbox'],obj['bbox'])

        def conflicts(other):
            a,b,c,d=other['bbox']
            return (a<=x<=c and b<=y<=d) or intersection(obj['bbox'],other['bbox'])>.2*area

        if min(abs(p-i/5) for p in (x,y) for i in range(1,5))<.012:
            yield row,col,obj,'grid_boundary_margin_lt_0.012'
        elif any(other is not obj and conflicts(other) for other in image['objects']):
            yield row,col,obj,'other_roi_covers_center_or_overlap_gt_20pct_target'
        else:
            yield row,col,obj,None


def format_l1(image, split, subset, row, col, obj, scope):
    stem=image['image_id']
    label=obj['answer']
    qid=scope['digest']([stem,row,col,scope['PROBE06_VERSION']])
    question=(f'Divide the displayed radiograph into a 5 by 5 grid. '
              f'What finding is centered in row {row+1} from the top, column {col+1} from the left?')
    public=dict(qa_id=qid,image_id=stem,split=split,subset=subset,question=question,
                evidence_task='question_conditioned_grounding')
    gold=dict(qa_id=qid,image_id=stem,patient_id=image['patient_id'],split=split,subset=subset,answer_class=label,
              answer_text=scope['G2_NAMES'][label],grid_row=row+1,grid_col=col+1,
              annotation_sha256=image['annotation_sha256'],annotation_member=image['annotation_member'],
              image_size=image['size'],review_status='annotation_derived_unreviewed',
              diagnosis_uncertain=image['diagnosis_uncertain'],evidence={k:v for k,v in obj.items() if k!='answer'})
    return dict(public=public,gold=gold)


def replay_l1(policy, attempts, catalog, splits, archived, scope, ledger, seed=42):
    keep_multiple='repeated_class_targets' in policy
    keep_singles='single_roi_eval' in policy
    archived_by_id={r['public']['qa_id']:r for r in archived}
    rows=[]
    auxiliary=defaultdict(list)
    for stem, image in catalog.items():
        split=splits.get(image['patient_id'],'unassigned')
        accepted=[]
        labels=set()
        for row,col,obj,geometry_reason in attempts[stem]:
            label=obj['answer']
            if split=='unassigned':
                ledger['L1','roi',split,label,'rejected','no_frozen_patient_split']+=1
            elif geometry_reason:
                ledger['L1','roi',split,label,'rejected',geometry_reason]+=1
            elif label in labels and not keep_multiple:
                ledger['L1','roi',split,label,'rejected','second_eligible_roi_of_same_finding_class']+=1
            else:
                labels.add(label)
                accepted.append((row,col,obj))
        pair=len(accepted)>=2
        for row,col,obj in accepted:
            if pair:
                subset='multi_question'
            elif split=='train':
                subset='auxiliary_train'
            elif keep_singles and len(image['objects'])==1:
                subset='single_finding_eval_candidate'
            else:
                reason = ('single_annotated_roi_eval_requires_D2' if len(image['objects'])==1
                          else 'eval_multi_roi_image_has_only_one_eligible_target')
                ledger['L1','roi',split,obj['answer'],'rejected',reason]+=1
                continue
            record=format_l1(image,split,subset,row,col,obj,scope)
            if subset=='auxiliary_train':
                auxiliary[obj['answer']].append(record)
            else:
                rows.append(record)

    rng=np.random.default_rng(seed)
    for label, candidates in sorted(auxiliary.items()):
        seen=Counter()
        ranked=[]
        for index in rng.permutation(len(candidates)):
            record=candidates[index]
            patient=record['gold']['patient_id']
            ranked.append((seen[patient],record))
            seen[patient]+=1
        ranked=[r for _,r in sorted(ranked,key=lambda item:item[0])]
        if 'uncap_auxiliary' not in policy:
            if keep_multiple:
                ranked=[r for _,r in sorted(enumerate(ranked),key=lambda item:(item[1]['public']['qa_id'] not in archived_by_id,item[0]))]
            rejected=ranked[750:]
            if rejected:
                ledger['L1','roi','train',label,'rejected','auxiliary_cap_750_per_class']+=len(rejected)
            ranked=ranked[:750]
        rows.extend(ranked)

    # Preserve every V1 public/gold row, including its original subset label.
    selected=[]
    for candidate in rows:
        qid=candidate['public']['qa_id']
        record=archived_by_id.get(qid,candidate)
        if qid in archived_by_id and candidate!=record:
            assert all({k:v for k,v in candidate[g].items() if k!='subset'}=={k:v for k,v in record[g].items() if k!='subset'}
                       for g in ('public','gold')), qid
        selected.append(record)
        gold=record['gold']
        ledger['L1','roi',gold['split'],gold['answer_class'],'accepted','archived_v1' if qid in archived_by_id else 'new_candidate']+=1
    assert set(archived_by_id)<={row['public']['qa_id'] for row in selected}
    return selected


def relative_attempts(catalog, scope):
    directions=(('above',1,False),('below',1,True),('to the left of',0,False),('to the right of',0,True))
    generated=scope['sem06d_relative'](catalog)
    accepted={(stem,r['gold']['anchor_evidence']['annotation_id'],r['gold']['relation']):r
              for stem,rows in generated.items() for r in rows}
    attempts=[]
    for stem,image in catalog.items():
        objects=image['objects']
        counts=Counter(obj['answer'] for obj in objects)
        if len(counts)<2:
            attempts.append((stem,'image','*','fewer_than_two_annotated_finding_classes',None))
            continue
        for anchor in objects:
            for relation,axis,positive in directions:
                record=accepted.pop((stem,anchor['annotation_id'],relation),None)
                reason=None
                label=record['gold']['answer_class'] if record else '*'
                a=anchor['bbox']
                j=1-axis
                if counts[anchor['answer']]!=1:
                    reason='anchor_finding_class_has_multiple_rois'
                else:
                    candidates=[obj for obj in objects if obj is not anchor and
                                (obj['bbox'][axis]>=a[axis+2] if positive else obj['bbox'][axis+2]<=a[axis]) and
                                min(a[j+2],obj['bbox'][j+2])>max(a[j],obj['bbox'][j])]
                    if not candidates:
                        reason='no_separated_target_in_directional_corridor'
                    elif len(candidates)>1:
                        reason='multiple_targets_in_directional_corridor'
                    else:
                        target=candidates[0]
                        label=target['answer']
                        b=target['bbox']
                        gap=b[axis]-a[axis+2] if positive else a[axis]-b[axis+2]
                        if gap<.02:
                            reason='directional_gap_lt_0.02'
                        elif not scope['sem06d_direction'](a,b,axis,positive):
                            reason='perpendicular_overlap_lt_15pct_shorter_span'
                assert bool(reason) != bool(record), (stem,anchor['annotation_id'],relation)
                attempts.append((stem,'anchor_direction',label,reason,record))
    assert not accepted
    return attempts


def replay_l2(policy, attempts, catalog, original, archived, splits, roster, scope, ledger):
    identity=scope['sem06d_identity']
    seen={identity(row) for row in original}
    result=list(original)
    archive_ids={r['public']['qa_id'] for r in archived}
    for record in original:
        gold=record['gold']
        ledger['L2','archived_original_qa',gold['split'],gold['answer_class'],'accepted','inherited_06c_original']+=1
    for stem,unit,label,reason,record in attempts:
        split=splits.get(catalog[stem]['patient_id'],'unassigned')
        if reason:
            ledger['L2',unit,split,label,'rejected',reason]+=1
            continue
        if split=='unassigned':
            ledger['L2',unit,split,label,'rejected','no_frozen_patient_split']+=1
            continue
        if split=='test' and record['gold']['patient_id'] not in roster and 'full_l2_test_roster' not in policy:
            ledger['L2',unit,split,label,'rejected','test_patient_has_no_v1_l1_test_qa']+=1
            continue
        key=identity(record)
        if key in seen:
            ledger['L2',unit,split,label,'rejected','duplicate_relative_identity_with_inherited_or_selected_qa']+=1
            continue
        seen.add(key)
        q,g=record['public'],record['gold']
        result.append(dict(public=dict(q,split=split),gold=dict(g,split=split)))
        ledger['L2',unit,split,label,'accepted','archived_v1' if q['qa_id'] in archive_ids else 'new_candidate']+=1
    assert archive_ids <= {row['public']['qa_id'] for row in result}
    return result


def generate(catalog,l1,l2,original,splits,roster,scope):
    grids={stem:list(grid_attempts(image,scope['probe06_intersection'])) for stem,image in catalog.items()}
    relatives=relative_attempts(catalog,scope)
    configs={}
    disposition=[]
    for name,policy in POLICIES.items():
        ledger=Counter()
        s1=replay_l1(policy,grids,catalog,splits,l1,scope,ledger)
        s2=replay_l2(policy,relatives,catalog,original,l2,splits,roster,scope,ledger)
        if name=='D0':
            assert s1==l1 and s2==l2
        assert sum(count for (level,unit,*_),count in ledger.items() if level=='L1')==sum(map(len,grids.values()))
        assert sum(count for (level,unit,*_),count in ledger.items() if level=='L2' and unit!='archived_original_qa')==len(relatives)
        assert sum(count for (*_,status,_reason),count in ledger.items() if status=='accepted')==len(s1)+len(s2)
        configs[name]=(s1,s2)
        for (level,unit,split,finding,status,reason),count in sorted(ledger.items()):
            disposition.append(dict(config=name,level=level,unit=unit,split=split,finding=finding,
                                    disposition=status,reason=reason,count=count))
    baseline={(level,row['public']['qa_id']):row for level,rows in zip(('L1','L2'),configs['D0'],strict=True) for row in rows}
    d5ids=set()
    for index,rows in enumerate(configs['D5'],1):
        d5ids.update((f'L{index}',row['public']['qa_id']) for row in rows)
    for config,(one,two) in configs.items():
        rows={(level,r['public']['qa_id']):r for level,rs in [('L1',one),('L2',two)] for r in rs}
        assert len(rows)==len(one)+len(two)
        assert rows.keys() <= d5ids
        assert all(rows[k]==v for k,v in baseline.items())
        for r in chain(one,two):
            assert splits[r['gold']['patient_id']]==r['public']['split']==r['gold']['split']
    return configs,disposition
