from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
import csv, hashlib, io, json, math, re, shutil, stat, zipfile
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
from ..io import sha as sha_file


# From pilot06a-tables.zip, source/cell_3.py

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()

def valid_box(box, size=(1, 1)):
    if not isinstance(box, (tuple, list)) or len(box) != 4: return False
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in box): return False
    x0, y0, x1, y1 = box; w, h = size
    return all(math.isfinite(x) for x in box) and 0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h

class GrazArchive:
    """Index outer ZIP, extracted subfolders, or original nested source ZIPs.

    Do not extractall, do not unpack all image parts, and reject ambiguous images.
    Nested ZIPs are copied locally once because ZipExtFile random seeks decompress
    the whole member repeatedly. CRC is checked by ZipFile on every full read.
    """
    def __init__(self, archive, cache):
        self.path = Path(archive); self.cache = Path(cache); self.cache.mkdir(parents=True, exist_ok=True)
        self.outer = zipfile.ZipFile(self.path); self.zips = [self.outer]
        central = []
        for info in self.outer.infolist():
            name = info.filename.replace('\\', '/')
            p = PurePosixPath(name)
            if p.is_absolute() or '..' in p.parts or ':' in name or stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError(f'Unsafe ZIP member: {name}')
            central.append([name, info.CRC, info.file_size, info.compress_size])
        # Content fingerprint of every member, no costly full multi-GB reread.
        self.fingerprint = digest(central)
        entries = [(self.outer, x.filename) for x in self.outer.infolist() if not x.is_dir()]
        for z, name in list(entries):
            base = PurePosixPath(name).name.lower()
            if base == 'folder_structure.zip' or re.fullmatch(r'images_part\d+\.zip', base):
                target = self.cache / (self.fingerprint[:16] + '_' + base)
                if not target.exists() or target.stat().st_size != z.getinfo(name).file_size:
                    temp = target.with_suffix('.partial')
                    with z.open(name) as src, temp.open('wb') as out: shutil.copyfileobj(src, out, 8*1024*1024)
                    temp.replace(target)
                nested = zipfile.ZipFile(target); self.zips.append(nested)
                entries.extend((nested, x.filename) for x in nested.infolist() if not x.is_dir())
        self.entries = entries
        self.images = defaultdict(list); self.annotations = defaultdict(list)
        csvs = []
        for z, name in entries:
            p = PurePosixPath(name.replace('\\', '/')); lower = p.as_posix().lower()
            if p.name.lower() == 'dataset.csv': csvs.append((z, name))
            if p.suffix.lower() == '.png': self.images[p.stem].append((z, name))
            # Supervisely is preferred to VOC, avoiding mixed coordinate conventions.
            if p.suffix.lower() == '.json' and '/ann/' in '/' + lower:
                self.annotations[p.stem.removesuffix('.png')].append(('supervisely', z, name))
            elif p.suffix.lower() == '.xml':
                self.annotations[p.stem.removesuffix('.png')].append(('voc', z, name))
        if len(csvs) != 1: raise ValueError(f'Expected one dataset.csv, found {len(csvs)}')
        raw = csvs[0][0].read(csvs[0][1])
        self.csv_sha256 = hashlib.sha256(raw).hexdigest()
        self.rows = list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
        required = {'filestem','patient_id','study_number','timehash','projection','laterality',
                    'initial_exam','cast','metal','diagnosis_uncertain','fracture_visible'}
        if not self.rows or required - self.rows[0].keys(): raise ValueError('dataset.csv is missing required GRAZ columns')
        if not self.annotations: raise ValueError('No original Supervisely /ann/*.json or PascalVOC XML found. CSV alone cannot supply gold boxes.')
        self._ann = {}

    def close(self):
        for z in reversed(self.zips): z.close()

    def annotation(self, stem):
        if stem in self._ann: return self._ann[stem]
        found = self.annotations.get(stem, [])
        preferred = [x for x in found if x[0] == 'supervisely'] or found
        if not preferred: raise ValueError('missing_annotation')
        if len(preferred) != 1: raise ValueError('duplicate_annotation')
        kind, z, name = preferred[0]; raw = z.read(name)
        if kind == 'supervisely':
            ann = json.loads(raw); size = [ann['size']['width'], ann['size']['height']]; boxes = []
            for obj in ann['objects']:
                if obj['classTitle'].lower() != 'fracture': continue
                pts = obj['points']['exterior']
                if obj.get('geometryType', 'rectangle') != 'rectangle' or len(pts) != 2: raise ValueError('non_rectangle_fracture')
                boxes.append([min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts)])
            convention = 'Supervisely rectangle corners; native xyxy'
        else:
            ann = ET.fromstring(raw); size = [int(ann.findtext('size/width')), int(ann.findtext('size/height'))]; boxes = []
            for obj in ann.findall('object'):
                if obj.findtext('name').lower() != 'fracture': continue
                box = [float(obj.findtext('bndbox/' + k)) for k in ('xmin','ymin','xmax','ymax')]
                # Conventional VOC 1-based inclusive pixels -> zero-based edges.
                box[0] -= 1; box[1] -= 1; boxes.append(box)
            convention = 'VOC 1-based inclusive -> native zero-based edges; visually audit'
        if any(not valid_box(b, size) for b in boxes): raise ValueError('invalid_annotation_box')
        result = dict(size=size, boxes=boxes, annotation_member=name,
                      annotation_sha256=hashlib.sha256(raw).hexdigest(), coordinate_source=convention)
        self._ann[stem] = result
        return result

    def materialize(self, stem, size, destination):
        entries = self.images.get(stem, [])
        if len(entries) != 1: raise ValueError(f'{stem}: expected one PNG, found {len(entries)}')
        z, name = entries[0]; info = z.getinfo(name)
        dest = Path(destination) / (stem + '.png'); dest.parent.mkdir(parents=True, exist_ok=True)
        # Read original PNG bytes (and verify CRC) even on resume, then hash cache.
        raw = z.read(name); expected = hashlib.sha256(raw).hexdigest()
        if not dest.exists() or sha_file(dest) != expected:
            temp = dest.with_suffix('.tmp'); temp.write_bytes(raw); temp.replace(dest)
        with Image.open(dest) as image:
            if list(image.size) != size: raise ValueError(f'PNG / annotation dimension mismatch: {stem}')
            image.verify()
        return dict(path=str(dest), sha256=expected, image_member=name, image_crc32=info.CRC)

G2_FINDINGS=('boneanomaly','bonelesion','foreignbody','fracture','metal','periostealreaction','pronatorsign','softtissue')

G2_SHAPES=dict(axis='line',boneanomaly='rectangle',bonelesion='polygon',foreignbody='rectangle',
    fracture='rectangle',metal='rectangle',periostealreaction='polygon',pronatorsign='rectangle',softtissue='rectangle',text='rectangle')

G2_NAMES=dict(boneanomaly='bone anomaly',bonelesion='bone lesion',foreignbody='foreign body',fracture='fracture',
    metal='metal implant',periostealreaction='periosteal reaction',pronatorsign='pronator quadratus sign',softtissue='soft-tissue swelling')

def template_patient(value):
    s=str(value).strip()
    if not s.isdigit():raise ValueError('Expected numeric GRAZ patient ID')
    return str(int(s))

class TemplateArchive(GrazArchive):
    """Reuse local/nested ZIP indexing, but preserve all object classes and geometry."""
    def __init__(self,path,cache,voc_coordinates='unknown'):
        super().__init__(path,cache);self._all_ann={};self.voc_coordinates=voc_coordinates
        self.class_shapes=dict(G2_SHAPES);self.meta_source=None
        metas=[(z,n) for z,n in self.entries if PurePosixPath(n).name=='meta.json' and 'supervisely' in n.lower()]
        if len(metas)>1:raise ValueError('Ambiguous Supervisely meta.json')
        if metas:
            z,n=metas[0];raw=z.read(n);meta=json.loads(raw)
            self.class_shapes.update({c['title'].lower():c['shape'] for c in meta['classes']})
            self.meta_source=dict(member=n,sha256=hashlib.sha256(raw).hexdigest())

    def all_annotation(self,stem):
        if stem in self._all_ann:return self._all_ann[stem]
        found=self.annotations.get(stem,[]);preferred=[x for x in found if x[0]=='supervisely'] or found
        if len(preferred)!=1:raise ValueError('Missing/duplicate annotation')
        kind,z,name=preferred[0];raw=z.read(name);ann_sha=hashlib.sha256(raw).hexdigest();objects=[]
        if kind=='supervisely':
            ann=json.loads(raw);size=[int(ann['size']['width']),int(ann['size']['height'])]
            tags={t if isinstance(t,str) else t['name']:True if isinstance(t,str) else t.get('value',True) for t in ann.get('tags',[])}
            for ordinal,obj in enumerate(ann['objects']):
                cls=obj['classTitle'].lower();shape=obj.get('geometryType',self.class_shapes.get(cls));pts=obj.get('points',{})
                exterior=pts.get('exterior',[]);interior=pts.get('interior',[])
                objects.append(dict(annotation_id=f'{ann_sha}:object:{ordinal}',original_id=obj.get('id'),ordinal=ordinal,
                    class_name=cls,geometry_type=shape,exterior=exterior,interior=interior))
            coordinates_verified=True
        else:
            ann=ET.fromstring(raw);w=ann.findtext('size/width');h=ann.findtext('size/height')
            if not w or not h:
                images=self.images.get(stem,[])
                if len(images)!=1:raise ValueError('VOC has no image size and no unique PNG')
                iz,member=images[0]
                with iz.open(member) as reader,Image.open(reader) as im:size=list(im.size)
            else:size=[int(w),int(h)]
            tags=None;coordinates_verified=self.voc_coordinates in ('source_zero_based','one_based_inclusive')
            for ordinal,obj in enumerate(ann.findall('object')):
                cls=obj.findtext('name').strip().lower();box=[float(obj.findtext('bndbox/'+k)) for k in ('xmin','ymin','xmax','ymax')]
                if self.voc_coordinates=='one_based_inclusive':box[0]-=1;box[1]-=1
                objects.append(dict(annotation_id=f'{ann_sha}:object:{ordinal}',original_id=None,ordinal=ordinal,class_name=cls,
                    geometry_type='voc_envelope',exterior=[[box[0],box[1]],[box[2],box[3]]],interior=[]))
        if min(size)<=0:raise ValueError('Invalid annotation size')
        counts=Counter();clinical=[]
        for obj in objects:
            cls=obj['class_name']
            if cls not in G2_SHAPES:raise ValueError('Unknown source object class: '+cls)
            counts[cls]+=1
            points=np.asarray(obj['exterior'],dtype=float)
            if cls in G2_FINDINGS:
                minimum=3 if obj['geometry_type']=='polygon' else 2
                if points.ndim!=2 or points.shape[1]!=2 or len(points)<minimum or not np.isfinite(points).all():raise ValueError('Malformed clinical geometry')
                box=[float(points[:,0].min()),float(points[:,1].min()),float(points[:,0].max()),float(points[:,1].max())]
                if coordinates_verified and not valid_box(box,size):raise ValueError('Out-of-bounds clinical geometry')
                obj['bbox_native']=box;clinical.append(obj)
        result=dict(size=size,objects=objects,clinical_objects=clinical,counts=dict(counts),labels=sorted({o['class_name'] for o in clinical}),
            annotation_member=name,annotation_sha256=ann_sha,format=kind,tags=tags,coordinates_verified=coordinates_verified,
            coordinate_policy='Supervisely native coordinates' if kind=='supervisely' else self.voc_coordinates,geometry_metadata=self.meta_source)
        self._all_ann[stem]=result;return result

PROBE06_VERSION = 'single-view-frozen-visual-feature-probe-06a'

PROBE06_SPLITS = ('train', 'validation', 'test')

PROBE06_PROJECTION = {'1': 'AP_PA', '2': 'lateral', '3': 'oblique'}

PROBE06_GRID = 5

def probe06_normalize(box, size):
    return [value/size[i % 2] for i, value in enumerate(box)]

def probe06_intersection(a, b):
    return max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))

def probe06_catalog(source, excluded=(), progress=lambda rows, **kwargs: rows):
    """Read original annotation geometry and verify image membership before splitting."""
    exclude = set(map(template_patient, excluded))
    pattern = re.compile(r'(\d+)_(\d+)_(\d+)_WRI-([LR])([123])_[MFO]\d+')
    records, problems, seen = {}, [], set()
    for row in progress(source.rows, desc='GRAZ annotations', unit='image'):
        stem, patient = row['filestem'], template_patient(row['patient_id'])
        if stem in seen:
            raise ValueError(f'Duplicate CSV filestem: {stem}')
        seen.add(stem)
        if patient in exclude:
            continue
        try:
            match = pattern.fullmatch(stem)
            expected = (int(patient), int(row['timehash']), int(row['study_number']),
                        row['laterality'], row['projection'])
            if not match or (*map(int, match.groups()[:3]), *match.groups()[3:]) != expected:
                raise ValueError('filename/metadata mismatch')
            if len(source.images.get(stem, [])) != 1:
                raise ValueError('missing/duplicate PNG')
            annotation = source.all_annotation(stem)
            if not annotation['coordinates_verified']:
                raise ValueError('unverified annotation coordinates')
            if not annotation['clinical_objects']:
                continue
        except (ValueError, KeyError, TypeError) as error:
            problems.append(dict(image_id=stem, patient_id=patient, reason=str(error)))
            continue
        # Preserve all original finding geometries for ambiguity checks and 06B grounding.
        objects = [
            dict(roi_id=digest([stem, obj['annotation_id']]), answer=obj['class_name'],
                 annotation_id=obj['annotation_id'], geometry_type=obj['geometry_type'],
                 exterior=obj['exterior'], interior=obj['interior'], bbox_native=obj['bbox_native'],
                 bbox=probe06_normalize(obj['bbox_native'], annotation['size']))
            for obj in annotation['clinical_objects']
        ]
        names_by_box = defaultdict(set)
        for obj in objects:
            names_by_box[tuple(obj['bbox'])].add(obj['answer'])
        # The same labeled box from one image provides one independent crop example.
        shapes = {(obj['answer'], tuple(obj['bbox'])): obj for obj in reversed(objects)
                  if len(names_by_box[tuple(obj['bbox'])]) == 1}
        if len(shapes) != len(objects):
            problems.append(dict(image_id=stem, patient_id=patient, reason='duplicate/conflicting ROI envelope'))
        tags = annotation.get('tags') or {}
        records[stem] = dict(image_id=stem, patient_id=patient, size=annotation['size'],
                             projection=PROBE06_PROJECTION[row['projection']],
                             annotation_member=annotation['annotation_member'],
                             annotation_sha256=annotation['annotation_sha256'],
                             diagnosis_uncertain=bool(tags.get('diagnosis_uncertain', False)),
                             objects=objects, probe_objects=list(shapes.values()))
    return records, problems

def probe06_split(records, seed):
    """Stratify patient groups on label presence, then freeze before ROI sampling."""
    labels_by_patient = defaultdict(set)
    for record in records.values():
        labels_by_patient[record['patient_id']].update(obj['answer'] for obj in record['probe_objects'])
    patients = sorted(labels_by_patient)
    if len(patients) < 9:
        raise ValueError('At least nine annotated patients are required for the three splits.')
    has_label = np.array([[label in labels_by_patient[p] for label in G2_FINDINGS] for p in patients])
    n_val = max(1, round(.15*len(patients)))
    chunks = [len(patients)-2*n_val, n_val, n_val]
    limits = np.cumsum(chunks)[:-1]
    counts = has_label.sum(0)
    expected = np.outer(np.asarray(chunks)/len(patients), counts)
    rng = np.random.default_rng(seed)
    best = None
    best_score = math.inf
    for _ in range(256):
        parts = np.split(rng.permutation(len(patients)), limits)
        actual = np.asarray([has_label[p].sum(0) for p in parts])
        missing = (actual == 0) & (counts >= 3)
        absent_train = (actual[0] == 0) & (counts > 0)
        score = float(np.square((actual-expected)/np.maximum(expected, 1)).sum())
        score += 1000*int(missing.sum()) + 10000*int(absent_train.sum())
        if score < best_score:
            best_score, best = score, parts
    return {patients[i]: split for split, indices in zip(PROBE06_SPLITS, best, strict=True) for i in indices}

def probe06_crop_box(box, size, margin=.10):
    x1, y1, x2, y2 = box
    width, height = size
    dx, dy = max((x2-x1)*margin, 1), max((y2-y1)*margin, 1)
    return [max(0, math.floor(x1-dx)), max(0, math.floor(y1-dy)),
            min(width, math.ceil(x2+dx)), min(height, math.ceil(y2+dy))]

def probe06_sample(records, splits, count, seed):
    """Balance class allocation as availability permits, prioritizing distinct patients."""
    by_split = defaultdict(lambda: defaultdict(list))
    for image in records.values():
        split = splits[image['patient_id']]
        for obj in image['probe_objects']:
            by_split[split][obj['answer']].append(dict(
                roi_id=obj['roi_id'], answer=obj['answer'], annotation_id=obj['annotation_id'],
                image_id=image['image_id'], patient_id=image['patient_id'], split=split,
                image_size=image['size'], projection=image['projection'],
                diagnosis_uncertain=image['diagnosis_uncertain'], geometry_type=obj['geometry_type'],
                bbox=obj['bbox'], bbox_native=obj['bbox_native'],
                crop_native=probe06_crop_box(obj['bbox_native'], image['size'])))
    rng = np.random.default_rng(seed)
    sizes = [count-2*round(.15*count), round(.15*count), round(.15*count)]
    selected = []
    for split, limit in zip(PROBE06_SPLITS, sizes, strict=True):
        available = by_split[split]
        ordered = {}
        for label in sorted(available, key=lambda key: (len(available[key]), key)):
            members = available[label]
            patients = Counter()
            ranked = []
            for index in rng.permutation(len(members)):
                row = members[index]
                ranked.append((patients[row['patient_id']], row))
                patients[row['patient_id']] += 1
            ordered[label] = [row for _, row in sorted(ranked, key=lambda item: item[0])]
        candidates = [bucket[i] for i in range(max(map(len, ordered.values()), default=0))
                      for bucket in ordered.values() if i < len(bucket)]
        selected.extend(candidates[:limit])
    return sorted(selected, key=lambda row: (row['image_id'], row['roi_id']))

def probe06_questions(records, splits, seed=42, auxiliary_cap=750):
    """Emit paired questions and an auxiliary train-only pool capped per finding."""
    public, gold = [], []
    auxiliary = defaultdict(list)
    for image in records.values():
        centers = defaultdict(list)
        for obj in image['objects']:
            x1, y1, x2, y2 = obj['bbox']
            x, y = (x1+x2)/2, (y1+y2)/2
            row, col = int(PROBE06_GRID*y), int(PROBE06_GRID*x)
            centers[row, col].append((obj, x, y))
        by_label = {}
        for (row, col), entries in sorted(centers.items()):
            if len(entries) != 1:
                continue
            obj, x, y = entries[0]
            if min(abs(p-i/PROBE06_GRID) for p in (x, y) for i in range(1, PROBE06_GRID)) < .012:
                continue

            def conflicts(other):
                a, b, c, d = other['bbox']
                intersection = probe06_intersection(obj['bbox'], other['bbox'])
                area = probe06_intersection(obj['bbox'], obj['bbox'])
                return (a <= x <= c and b <= y <= d) or intersection > .2*area

            if any(other is not obj and conflicts(other) for other in image['objects']):
                continue
            by_label.setdefault(obj['answer'], (row, col, obj))
        split = splits[image['patient_id']]
        pair = len(by_label) >= 2
        if not pair and split != 'train':
            continue
        for label, (row, col, obj) in by_label.items():
            qa_id = digest([image['image_id'], row, col, PROBE06_VERSION])
            subset = 'multi_question' if pair else 'auxiliary_train'
            question = dict(qa_id=qa_id, image_id=image['image_id'], split=split, subset=subset,
                question=(f'Divide the displayed radiograph into a {PROBE06_GRID} by {PROBE06_GRID} grid. '
                          f'What finding is centered in row {row+1} from the top, column {col+1} from the left?'),
                evidence_task='question_conditioned_grounding')
            target = dict(qa_id=qa_id, image_id=image['image_id'], patient_id=image['patient_id'],
                split=split, subset=subset, answer_class=label, answer_text=G2_NAMES[label], grid_row=row+1, grid_col=col+1,
                annotation_sha256=image['annotation_sha256'], annotation_member=image['annotation_member'],
                image_size=image['size'], review_status='annotation_derived_unreviewed',
                diagnosis_uncertain=image['diagnosis_uncertain'],
                evidence={key: value for key, value in obj.items() if key != 'answer'})
            if pair:
                public.append(question)
                gold.append(target)
            else:
                auxiliary[label].append((question, target))
    rng = np.random.default_rng(seed)
    for label in sorted(auxiliary):
        items = auxiliary[label]
        ranked = []
        seen = Counter()
        for i in rng.permutation(len(items)):
            question, target = items[i]
            patient = target['patient_id']
            ranked.append((seen[patient], question, target))
            seen[patient] += 1
        for _, question, target in sorted(ranked, key=lambda record: record[0])[:auxiliary_cap]:
            public.append(question)
            gold.append(target)
    return public, gold

def probe06_inventory(records, splits, rois, gold, problems):
    return {
        'available_images': len(records),
        'issues': dict(Counter(row['reason'] for row in problems)),
        'vqa_auxiliary_train_by_class': dict(Counter(row['answer_class'] for row in gold
            if row['subset'] == 'auxiliary_train')),
        'splits': {split: {
            'patients': sum(value == split for value in splits.values()),
            'available_roi_by_class': dict(Counter(obj['answer'] for image in records.values()
                if splits[image['patient_id']] == split for obj in image['probe_objects'])),
            'sampled_roi_by_class': dict(Counter(row['answer'] for row in rois if row['split'] == split)),
            'sampled_roi_patients': len({row['patient_id'] for row in rois if row['split'] == split}),
            'vqa_by_class': dict(Counter(row['answer_class'] for row in gold
                if row['split'] == split and row['subset'] == 'multi_question')),
            'vqa_images': len({row['image_id'] for row in gold
                if row['split'] == split and row['subset'] == 'multi_question'}),
        } for split in PROBE06_SPLITS},
    }

# From pilot06c-both-combined-tables.zip, source/cell_3.py

ALIGN06C_VERSION = 'single-view-question-region-contrastive-fusion-06c'

def align06c_relative(source, rows):
    """Draft L2 from QA finding pairs with a unique annotated anchor and target."""
    by_image = defaultdict(list)
    for item in rows:
        if item['public']['subset']=='multi_question':
            by_image[item['public']['image_id']].append(item)
    output=[]
    for stem,group in by_image.items():
        annotation=source.all_annotation(stem)
        width,height=annotation['size']
        objects=[(o['class_name'],o['annotation_id'],[v/(width if i%2==0 else height)
                       for i,v in enumerate(o['bbox_native'])]) for o in annotation['clinical_objects']]
        if annotation['annotation_sha256']!=group[0]['gold']['annotation_sha256']:
            raise ValueError('L2 source annotation differs from frozen cohort')
        for item in group:
            gold=item['gold']
            target_id=gold['evidence']['annotation_id']
            for peer in group:
                anchor=peer['gold']
                if anchor['answer_class']==gold['answer_class'] or sum(o[0]==anchor['answer_class'] for o in objects)!=1:
                    continue
                anchor_id=anchor['evidence']['annotation_id']
                box=anchor['evidence']['bbox']
                for relation,side in [('above',lambda b: b[3]+.02<=box[1]),('below',lambda b: b[1]-.02>=box[3])]:
                    candidates=[o[1] for o in objects if o[1]!=anchor_id and side(o[2])
                                  and max(box[0],o[2][0])<min(box[2],o[2][2])]
                    if candidates!=[target_id]:
                        continue
                    qid=digest([gold['qa_id'],anchor_id,relation,ALIGN06C_VERSION])
                    output.append(dict(public=dict(item['public'], qa_id=qid, parent_qa_id=gold['qa_id'], level='L2',
                        question=f"What finding is directly {relation} the {G2_NAMES[anchor['answer_class']]} in this radiograph?"),
                        gold=dict(gold,qa_id=qid,anchor_annotation_id=anchor_id,relation=relation)))
    return output

# From pilot06d-both-all.zip, source/cell_3.py

SEM06D_VERSION = 'single-view-semantic-grounding-evidence-verification-06d'

SEM06D_SCOPE = ('train', 'validation', 'test')

def sem06d_direction(anchor, box, axis, positive):
    perpendicular = 1-axis
    overlap = min(anchor[perpendicular+2],box[perpendicular+2])-max(anchor[perpendicular],box[perpendicular])
    shortest = min(anchor[perpendicular+2]-anchor[perpendicular],box[perpendicular+2]-box[perpendicular])
    gap = box[axis]-anchor[axis+2] if positive else anchor[axis]-box[axis+2]
    return gap >= .02 and overlap >= .15*shortest

def sem06d_relative(records):
    choices = defaultdict(list)
    directions = [('above',1,False),('below',1,True),('to the left of',0,False),('to the right of',0,True)]
    for stem,image in records.items():
        objects = image['objects']
        if len({obj['answer'] for obj in objects}) < 2:
            continue
        counts = Counter(obj['answer'] for obj in objects)
        for anchor in objects:
            if counts[anchor['answer']] != 1:
                continue
            for name,axis,positive in directions:
                a=anchor['bbox']
                j=1-axis
                candidates=[obj for obj in objects if obj is not anchor and
                    (obj['bbox'][axis] >= a[axis+2] if positive else obj['bbox'][axis+2] <= a[axis])
                    and min(a[j+2],obj['bbox'][j+2])>max(a[j],obj['bbox'][j])]
                if len(candidates)!=1:
                    continue
                target=candidates[0]
                if not sem06d_direction(a,target['bbox'],axis,positive):
                    continue
                pair=digest([SEM06D_VERSION,stem,name,anchor['annotation_id'],target['annotation_id']])
                anchor_name=G2_NAMES[anchor['answer']]
                public=dict(qa_id=pair,image_id=stem,level='L2',relation=name,anchor_finding=anchor['answer'],
                    question=f'What finding is directly {name} the {anchor_name} on the displayed radiograph?',
                    subset='multi_question')
                gold=dict(qa_id=pair,image_id=stem,patient_id=image['patient_id'],answer_class=target['answer'],
                          answer_text=G2_NAMES[target['answer']],image_size=image['size'],relation=name,
                          annotation_sha256=image['annotation_sha256'],annotation_member=image['annotation_member'],
                          diagnosis_uncertain=image['diagnosis_uncertain'],review_status='annotation_derived_unreviewed',
                          evidence={k:v for k,v in target.items() if k!='answer'},anchor_evidence=anchor)
                choices[stem].append(dict(public=public,gold=gold))
    return choices

def sem06d_identity(row):
    gold=row['gold']
    return (row['public']['image_id'],gold['relation'],gold['evidence']['annotation_id'],
            gold.get('anchor_annotation_id',gold.get('anchor_evidence',{}).get('annotation_id')))

def sem06d_validate_split(rows,splits,l1_test_patients):
    ids=set()
    for r in rows:
        q,g=r['public'],r['gold']
        if (q['qa_id'] in ids or q['qa_id']!=g['qa_id'] or q['image_id']!=g['image_id']
            or q['split']!=g['split'] or g['split'] not in SEM06D_SCOPE
            or splits.get(g['patient_id'])!=g['split']
            or (g['split']=='test' and g['patient_id'] not in l1_test_patients)):
            raise ValueError('L2 QA disagrees with the frozen 06C cohort or split')
        ids.add(q['qa_id'])

def sem06d_l2_expand(records,original,splits,l1_test_patients):
    """Extend L2 while preserving the existing split and original test patient roster."""
    seen={sem06d_identity(r) for r in original}
    expanded=[]
    for _,rows in sorted(sem06d_relative(records).items()):
        for r in rows:
            gold=r['gold']
            split=splits.get(gold['patient_id'])
            if split is None or (split=='test' and gold['patient_id'] not in l1_test_patients):
                continue
            key=sem06d_identity(r)
            if key in seen:
                continue
            seen.add(key)
            expanded.append(dict(public=dict(r['public'],split=split),
                                 gold=dict(gold,split=split)))
    combined=original+expanded
    sem06d_validate_split(combined,splits,l1_test_patients)
    return combined

def sem06d_count(rows):
    return {split:dict(qa=len(group),patients=len({r['gold']['patient_id'] for r in group}),
                       images=len({r['public']['image_id'] for r in group}))
            for split in SEM06D_SCOPE
            for group in [[r for r in rows if r['public']['split']==split]]}
