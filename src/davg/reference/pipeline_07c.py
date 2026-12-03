from collections import Counter, defaultdict

from pathlib import Path, PurePosixPath

import csv

import hashlib

import io

import json

import math

import random

import re

import shutil

import stat

import zipfile

import xml.etree.ElementTree as ET

import numpy as np

from PIL import Image, ImageDraw

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()

def sha_file(path):
    with open(path, 'rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def save_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)

def save_lines(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(''.join(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n' for r in rows), encoding='utf-8')
    temp.replace(path)

def read_lines(path):
    return [json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines() if s.strip()]

def write_csv(path, rows):
    rows = list(rows); path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys); writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k, v in row.items()})

def valid_box(box, size=(1, 1)):
    if not isinstance(box, (tuple, list)) or len(box) != 4: return False
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in box): return False
    x0, y0, x1, y1 = box; w, h = size
    return all(math.isfinite(x) for x in box) and 0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h

def box_iou(a, b):
    if a is None or b is None: return 0.
    inter = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter)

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

def render_native(path):
    with Image.open(path) as im: array = np.asarray(im)
    if array.ndim == 3: return Image.fromarray(array.astype(np.uint8)).convert('RGB')
    if array.ndim != 2 or array.dtype.kind not in 'ui': raise ValueError('Expected integer radiograph PNG')
    # Deterministic image-wide window; no label-dependent contrast or resizing.
    lo, hi = np.percentile(array, [.05, 99.95])
    if hi <= lo: raise ValueError(f'Constant radiograph: {path}')
    return Image.fromarray(np.rint(np.clip((array.astype(float)-lo)/(hi-lo),0,1)*255).astype(np.uint8)).convert('RGB')

from collections import Counter,defaultdict

from pathlib import Path,PurePosixPath

from contextlib import contextmanager

import csv

import hashlib

import io

import json

import math

import random

import re

import threading

import time

import zipfile

import xml.etree.ElementTree as ET

import numpy as np

from PIL import Image,ImageDraw

G2_FINDINGS=('boneanomaly','bonelesion','foreignbody','fracture','metal','periostealreaction','pronatorsign','softtissue')

G2_SHAPES=dict(axis='line',boneanomaly='rectangle',bonelesion='polygon',foreignbody='rectangle',
    fracture='rectangle',metal='rectangle',periostealreaction='polygon',pronatorsign='rectangle',softtissue='rectangle',text='rectangle')

G2_NAMES=dict(boneanomaly='bone anomaly',bonelesion='bone lesion',foreignbody='foreign body',fracture='fracture',
    metal='metal implant',periostealreaction='periosteal reaction',pronatorsign='pronator quadratus sign',softtissue='soft-tissue swelling')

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

import csv

import hashlib

import io

import json

import math

import os

import random

import re

import time

import zipfile

from collections import Counter, defaultdict

from itertools import combinations

from pathlib import Path, PurePosixPath

import numpy as np

from PIL import Image, ImageDraw

def ao_loader(model_id,revision,token,*,dtype=None,quantization_config=None):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    options = {} if quantization_config is None else {'quantization_config':quantization_config}
    model = AutoModelForImageTextToText.from_pretrained(model_id,revision=revision,token=token,
        torch_dtype=torch.bfloat16 if dtype is None else dtype,device_map={'':0},attn_implementation='sdpa',**options).eval()
    processor = AutoProcessor.from_pretrained(model_id,revision=revision,token=token)
    return model,processor

from collections import defaultdict

import gc

from pathlib import Path

import tempfile

import numpy as np

from PIL import Image, ImageOps

def probe06_qwen_grid(tokens, height, width, merge):
    # The vision tower stores patches in (block y, block x, inner y, inner x) order.
    if height % merge or width % merge or len(tokens) != height*width:
        raise ValueError('Invalid Qwen patch grid')
    blocks = tokens.reshape(height//merge, width//merge, merge, merge, -1)
    return blocks.permute(0, 2, 1, 3, 4).reshape(height, width, -1)

def probe06_pool(grid, boxes, content):
    """Mean of spatial tokens weighted by overlap with native image/ROI area."""
    import torch
    height, width, _ = grid.shape
    x, y, content_w, content_h = content
    roi = torch.as_tensor(boxes, device=grid.device, dtype=torch.float32)
    bx1, by1, bx2, by2 = roi.unbind(1)
    xedge = torch.arange(width+1, device=grid.device, dtype=torch.float32)/width
    yedge = torch.arange(height+1, device=grid.device, dtype=torch.float32)/height
    wx = (torch.minimum((x+bx2*content_w)[:, None], xedge[1:]) -
          torch.maximum((x+bx1*content_w)[:, None], xedge[:-1])).clamp_min(0)
    wy = (torch.minimum((y+by2*content_h)[:, None], yedge[1:]) -
          torch.maximum((y+by1*content_h)[:, None], yedge[:-1])).clamp_min(0)
    weights = (wy[:, :, None]*wx[:, None, :]).flatten(1)
    totals = weights.sum(1, keepdim=True)
    if not torch.all(totals > 0):
        raise ValueError('ROI does not intersect the feature grid')
    pooled = (weights/totals) @ grid.flatten(0, 1).float()
    if not torch.isfinite(pooled).all():
        raise ValueError('Non-finite pooled visual features')
    return pooled.cpu().numpy()

class Probe06Vision:
    def __init__(self, backend, model, processor):
        import torch
        self.backend = backend
        self.image_processor = processor.image_processor
        self.content_identity = (0, 0, 1, 1)
        model.requires_grad_(False).eval()
        if getattr(model, 'is_quantized', False):
            raise ValueError('The frozen vision tower uses original non-quantized model weights')
        if backend == 'medgemma':
            self.vision = model.model.vision_tower
            self.projector = model.model.multi_modal_projector
            self.canvas = int(model.config.vision_config.image_size)
            self.bridge = self.projector
            required = {p.dtype for module in (self.vision, self.projector)
                        for p in module.parameters() if p.is_floating_point()}
        elif backend == 'qwen3_vl_4b':
            self.vision = model.model.visual
            self.merge = self.vision.spatial_merge_size
            self.bridge = self.vision.merger
            required = {p.dtype for p in self.vision.parameters() if p.is_floating_point()}
        else:
            raise ValueError(f'Unknown backend: {backend}')
        if required != {torch.bfloat16}:
            raise ValueError(f'Expected BF16 weights in the frozen vision components, got {required}')
        self.device = next(self.vision.parameters()).device

    def spatial(self, images):
        import torch
        with torch.inference_mode():
            if self.backend == 'medgemma':
                prepared, content = [], []
                for image in images:
                    resized = ImageOps.contain(image, (self.canvas, self.canvas), Image.Resampling.BILINEAR)
                    w, h = resized.size
                    left, top = (self.canvas-w)//2, (self.canvas-h)//2
                    square = Image.new('RGB', (self.canvas, self.canvas))
                    square.paste(resized, (left, top))
                    prepared.append(square)
                    content.append((left/self.canvas, top/self.canvas, w/self.canvas, h/self.canvas))
                values = self.image_processor(images=prepared, do_pan_and_scan=False,
                    size={'height': self.canvas, 'width': self.canvas},
                    return_tensors='pt')['pixel_values'].to(self.device, torch.bfloat16)
                if values.ndim != 4 or values.shape[-2:] != (self.canvas, self.canvas):
                    raise ValueError('Unexpected MedGemma pixel layout')
                pre = self.vision(pixel_values=values).last_hidden_state
                post = self.projector(pre)
                p, q = self.projector.patches_per_image, self.projector.tokens_per_side
                grids = [(1, p, p)]*len(images)
                deep = [()]*len(images)
                before = pre.reshape(len(images), p, p, -1)
                after = post.reshape(len(images), q, q, -1)
            else:
                # Bound native-aspect images by the same area budget as 05.4.
                encoded = self.image_processor(images=images, return_tensors='pt',
                    size={'shortest_edge': 56**2, 'longest_edge': 896**2})
                grids = [tuple(row) for row in encoded['image_grid_thw'].tolist()]
                if len(grids) != len(images) or any(t != 1 for t, _, _ in grids):
                    raise ValueError('Expected one temporal grid per Qwen image')
                values = encoded['pixel_values'].to(self.device, torch.bfloat16)
                grid_thw = encoded['image_grid_thw'].to(self.device)
                captured = []
                hook = self.bridge.register_forward_pre_hook(lambda module, args: captured.append(args[0]))
                try:
                    post, deepstack = self.vision(values, grid_thw=grid_thw)
                finally:
                    hook.remove()
                if len(captured) != 1:
                    raise ValueError('Expected one Qwen final visual merger input')
                pre = captured[0]
                sizes = [h*w for _, h, w in grids]
                before = [probe06_qwen_grid(chunk, h, w, self.merge)
                          for chunk, (_, h, w) in zip(pre.split(sizes), grids, strict=True)]
                after = [chunk.reshape(h//self.merge, w//self.merge, -1)
                         for chunk, (_, h, w) in zip(post.split([s//self.merge**2 for s in sizes]),
                                                    grids, strict=True)]
                projected_sizes = [s//self.merge**2 for s in sizes]
                layers = [value.split(projected_sizes) for value in deepstack]
                deep = list(zip(*layers, strict=True)) if layers else [()]*len(grids)
                content = [self.content_identity]*len(grids)
            if pre.dtype != torch.bfloat16 or post.dtype != torch.bfloat16:
                raise ValueError('Vision features did not use BF16 before and after the visual bridge')
            return list(zip(before, after, content, grids, deep, strict=True))

    def features(self, images, requests):
        import torch
        with torch.inference_mode():
            spatial = self.spatial(images)
            return [
                (probe06_pool(a, boxes, window), probe06_pool(b, boxes, window),
                 tuple(a.shape[:2]), tuple(b.shape[:2]))
                for (a, b, window, _, _), boxes in zip(spatial, requests, strict=True)
            ]

    def batched(self, images, requests, batch_size):
        import torch
        outputs = []
        while len(outputs) < len(images):
            start = len(outputs)
            end = min(len(images), start+batch_size)
            try:
                outputs.extend(self.features(images[start:end], requests[start:end]))
                continue
            except torch.cuda.OutOfMemoryError:
                if end-start == 1:
                    raise
            batch_size = max(1, (end-start)//2)
            gc.collect()
            if self.device.type == 'cuda':
                torch.cuda.empty_cache()
            print(f'GPU memory exhausted; retrying with batch={batch_size}', flush=True)
        return outputs, batch_size

import json

import re

from collections import defaultdict

import torch

ALIGN06B_COMMON = ('boneanomaly', 'fracture', 'metal', 'periostealreaction', 'pronatorsign', 'softtissue')

ALIGN06B_GRID_PATTERN = r'row ([1-5]) from the top, column ([1-5]) from the left\?'

def align06b_grid_box(question):
    match = re.search(ALIGN06B_GRID_PATTERN, question)
    if not match:
        raise ValueError('Expected the frozen spatial VQA question template')
    row, col = map(int, match.groups())
    return [(col-1)/5, (row-1)/5, col/5, row/5]

def align06b_image_manifest(rows):
    images = {}
    for row in rows:
        g = row['gold']
        images[g['image_id']] = {'size': g['image_size'], 'annotation_sha256': g['annotation_sha256']}
    return images

def align06b_cell_bounds(height, width, content, device):
    y, x = torch.meshgrid(torch.arange(height, device=device, dtype=torch.float32),
                          torch.arange(width, device=device, dtype=torch.float32), indexing='ij')
    left, top, w, h = content
    # Return native-normalized edges, with padding-only tokens collapsed at the border.
    return torch.stack(((x/width-left)/w, (y/height-top)/h,
                        ((x+1)/width-left)/w, ((y+1)/height-top)/h), -1).reshape(-1, 4).clamp(0, 1)

def align06b_mass(bounds, box=None):
    if box is None:
        lower, upper = bounds[:, :2], bounds[:, 2:]
    else:
        xyxy = bounds.new_tensor(box)
        lower, upper = torch.maximum(bounds[:, :2], xyxy[:2]), torch.minimum(bounds[:, 2:], xyxy[2:])
    return (upper-lower).clamp_min(0).prod(-1)

def align06b_attention_box(weights, bounds, point_mass=.8):
    """Decode the peak point and marginal central-mass rectangle in native coordinates."""
    weights, bounds = weights.detach().cpu(), bounds.detach().cpu()
    peak = bounds[weights.argmax()].reshape(2, 2).mean(0).tolist()
    centers = (bounds[:, :2]+bounds[:, 2:])/2
    lower, upper = [], []
    for axis in range(2):
        order = centers[:, axis].argsort()
        cdf = weights[order].cumsum(0)
        q = [(1-point_mass)/2, (1+point_mass)/2]
        cut = torch.searchsorted(cdf, cdf.new_tensor(q)).clamp_max(len(order)-1)
        lower.append(float(bounds[order[cut[0]], axis]))
        upper.append(float(bounds[order[cut[1]], axis+2]))
    return peak, lower+upper

from contextlib import contextmanager

from functools import lru_cache

from pathlib import Path

import torch

from torch import nn

import torch.nn.functional as F

def align06b_coarsen(grid, limit):
    """Area-weighted resampling into a regular lattice with unchanged image coordinates."""
    h, w, _ = grid.shape
    if max(h, w) <= limit:
        return grid

    def weights(old, new):
        edges = torch.arange(old+1, device=grid.device, dtype=torch.float32)/old
        targets = torch.arange(new+1, device=grid.device, dtype=torch.float32)/new
        return (torch.minimum(targets[1:, None], edges[None, 1:])
                - torch.maximum(targets[:-1, None], edges[None, :-1])).clamp_min(0)*new

    nh, nw = max(1, round(h*limit/max(h, w))), max(1, round(w*limit/max(h, w)))
    y, x = weights(h, nh), weights(w, nw)
    return torch.einsum('ij,jkc,lk->ilc', y, grid.float(), x).to(grid.dtype)

class Align06bStore:
    """Per-image BF16 tensors shared by questions and experiment arms."""
    def __init__(self, path, protocol):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.signature = digest(protocol)
        self.get = lru_cache(maxsize=16)(self._get)

    def _get(self, stem):
        with torch.inference_mode(False):
            value = torch.load(self.path/f'{stem}.pt', map_location='cpu', weights_only=True)
        if value['signature'] != self.signature:
            raise ValueError(f'Vision cache protocol changed for {stem}')
        return value

    def build(self, source, images, vision, native_path, batch_size, limit, progress):
        pending = []
        for stem, record in sorted(images.items()):
            if (self.path/f'{stem}.pt').is_file():
                prior = self.get(stem)
                if prior['annotation_sha256'] != record['annotation_sha256']:
                    raise ValueError(f'Vision cache annotation changed for {stem}')
            else:
                pending.append((stem, record))
        self.get.cache_clear()
        for start in progress(range(0, len(pending), batch_size), desc='Full-image BF16 grids'):
            group = pending[start:start+batch_size]
            loaded, image_sha = [], []
            for stem, item in group:
                annotation = source.all_annotation(stem)
                if (annotation['annotation_sha256'] != item['annotation_sha256']
                    or annotation['size'] != item['size']):
                    raise ValueError(f'PNG annotation differs from Pilot 06A for {stem}')
                file = source.materialize(stem, item['size'], native_path)
                loaded.append(render_native(file['path']))
                image_sha.append(file['sha256'])
            offset, size = 0, len(loaded)
            while offset < len(loaded):
                try:
                    stop = min(offset+size, len(loaded))
                    grids = vision.spatial(loaded[offset:stop])
                except torch.cuda.OutOfMemoryError:
                    if stop-offset == 1:
                        raise
                    size = max(1, (stop-offset)//2)
                    torch.cuda.empty_cache()
                    print(f'GPU memory exhausted during extraction; retrying with batch={size}', flush=True)
                    continue
                for i, (pre, post, content, grid_thw, deep) in enumerate(grids, start=offset):
                    stem, item = group[i]
                    value = dict(signature=self.signature, annotation_sha256=item['annotation_sha256'],
                        source_sha256=image_sha[i], original_grid=list(pre.shape[:2]),
                        pre=align06b_coarsen(pre, limit).cpu().contiguous(),
                        post=post.flatten(0, 1).contiguous().cpu(), content=list(content),
                        grid_thw=list(grid_thw), deep=[layer.contiguous().cpu().clone() for layer in deep])
                    path = self.path/f'{stem}.pt'
                    temp = path.with_suffix('.partial')
                    torch.save(value, temp)
                    temp.replace(path)
                offset = stop

class Align06bLoRA(nn.Module):
    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        self.enabled = True
        self.scale = 2.0
        self.a = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        nn.init.kaiming_uniform_(self.a, a=5**.5)

    def forward(self, x):
        value = self.base(x)
        if not self.enabled:
            return value
        low_rank = F.linear(F.linear(x, self.a.to(x.dtype)), self.b.to(x.dtype))
        return value + low_rank*self.scale

class Align06bEvidence(nn.Module):
    def __init__(self, vision_width, text_width, hidden=128):
        super().__init__()
        self.question_in = nn.Linear(text_width, hidden)
        self.question = nn.GRU(hidden, hidden, batch_first=True)
        self.keys = nn.Linear(vision_width+4, hidden)
        self.region = nn.Sequential(nn.LayerNorm(vision_width), nn.Linear(vision_width, text_width))
        self.gate = nn.Parameter(torch.tensor(-2.0))

    def forward(self, mode, pre, bounds, q, lengths, boxes):
        if mode == 'learned':
            enc = self.question(self.question_in(q.float()))[0]
            query = enc[torch.arange(len(lengths), device=q.device), lengths-1]
        vectors, weights, log_weights = [], [], []
        for i, (features, cell) in enumerate(zip(pre, bounds, strict=True)):
            visual = features.float()
            if mode == 'learned':
                valid = align06b_mass(cell) > 0
                keys = self.keys(torch.cat((F.normalize(visual)*visual.shape[1]**.5, cell), -1))
                scores = (keys @ query[i])/query.shape[-1]**.5
                log_weight = F.log_softmax(scores.float().masked_fill(~valid, -torch.inf), dim=0)
                weight = log_weight.exp()
            else:
                mass = align06b_mass(cell, boxes[i])
                if not torch.any(mass > 0):
                    raise ValueError('Evidence box has no feature overlap')
                weight = mass/mass.sum()
                log_weight = None
            weights.append(weight)
            log_weights.append(log_weight)
            vectors.append(weight @ visual)
        return self.region(torch.stack(vectors))*self.gate.sigmoid(), weights, log_weights

class Align06bVLM:
    def __init__(self, model, processor, backend, store, rank, vision_width):
        self.model, self.processor, self.backend, self.store = model, processor, backend, store
        self.embedding = model.get_input_embeddings()
        self.device = self.embedding.weight.device
        self.tokenizer = processor.tokenizer
        self.image_token = int(model.config.image_token_id)
        self.pad = self.tokenizer.pad_token_id
        end_token = '<end_of_turn>' if backend == 'medgemma' else '<|im_end|>'
        self.eos = self.tokenizer.convert_tokens_to_ids(end_token)
        generation_eos = model.generation_config.eos_token_id
        self.stops = {generation_eos} if isinstance(generation_eos, int) else set(generation_eos or [])
        if self.pad is None or not isinstance(self.eos, int) or self.eos == self.tokenizer.unk_token_id:
            raise ValueError('Tokenizer needs the native padding and end-of-turn tokens')
        self.stops.add(self.eos)
        if self.embedding.weight.dtype != torch.bfloat16 or not all(not p.requires_grad for p in model.parameters()):
            raise ValueError('Expected a frozen, non-quantized BF16 base VLM')
        self.adapters = {}
        for i, layer in enumerate(model.model.language_model.layers):
            for name in ('q_proj', 'v_proj'):
                adapter = Align06bLoRA(getattr(layer.self_attn, name), rank)
                setattr(layer.self_attn, name, adapter)
                self.adapters[f'layer.{i}.{name}'] = adapter
        if not self.adapters:
            raise ValueError('No decoder attention layers were adapted')
        self.evidence = Align06bEvidence(vision_width, self.embedding.weight.shape[1]).to(self.device)
        self.prompt = lru_cache(maxsize=512)(self._prompt)
        self.answer = lru_cache(maxsize=8)(self._answer)

    def trainable(self, arm):
        params = {f'{key}.{name}': getattr(adapter, name)
                  for key, adapter in self.adapters.items() for name in ('a', 'b')}
        if arm in ('M2', 'M3', 'M4', 'M5'):
            params.update({f'evidence.{k}': v for k, v in self.evidence.named_parameters()})
        return params

    def restore(self, arm, state):
        params = self.trainable(arm)
        if params.keys() != state.keys():
            raise ValueError('Checkpoint parameters do not match the requested arm')
        with torch.no_grad():
            for name, param in params.items():
                param.copy_(state[name])

    def _prompt(self, question, n_image):
        text = question+'\nAnswer with one short finding name.'
        messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type':'text', 'text':text}]}]
        raw = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        if self.backend == 'medgemma':
            placeholder = self.processor.boi_token
            sequence = self.processor.full_image_sequence
        else:
            placeholder = self.processor.image_token
            sequence = placeholder*n_image
        if raw.count(placeholder) != 1:
            raise ValueError('Native chat template must contain one image placeholder')
        expanded = raw.replace(placeholder, sequence, 1)
        add_special = not (self.tokenizer.bos_token and expanded.startswith(self.tokenizer.bos_token))
        ids = self.tokenizer(expanded, add_special_tokens=add_special).input_ids
        if ids.count(self.image_token) != n_image:
            raise ValueError('Chat image tokens differ from cached VLM visual feature count')
        question_ids = self.tokenizer(question, add_special_tokens=False).input_ids
        return ids, question_ids

    def _answer(self, value):
        return self.tokenizer(value, add_special_tokens=False).input_ids+[self.eos]

    def pack(self, rows, targets, arm, override):
        visuals = [self.store.get(r['public']['image_id']) for r in rows]
        prompts, questions = zip(*(self.prompt(r['public']['question'], len(v['post']))
                                  for r, v in zip(rows, visuals, strict=True)), strict=True)
        n_prompt = max(map(len, prompts))
        pids = [[self.pad]*(n_prompt-len(p))+p for p in prompts]
        masks = [[0]*(n_prompt-len(p))+[1]*len(p) for p in prompts]
        labels = None
        if targets:
            answers = [self.answer(r['gold']['answer_text']) for r in rows]
            length = max(map(len, answers))
            labels = []
            for p, m, a in zip(pids, masks, answers, strict=True):
                missing = length-len(a)
                p.extend(a+[self.pad]*missing)
                m.extend([1]*len(a)+[0]*missing)
                labels.append(a+[-100]*missing)
        def ids(values):
            return torch.tensor(values, dtype=torch.long, device=self.device)
        inputs = dict(input_ids=ids(pids), attention_mask=ids(masks),
                      pixel_values=torch.empty(len(rows), 1, device=self.device, dtype=torch.bfloat16))
        if self.backend == 'medgemma':
            inputs['token_type_ids'] = inputs['input_ids'].eq(self.image_token).long()
        else:
            inputs['image_grid_thw'] = ids([v['grid_thw'] for v in visuals])
        residual, weights, log_weights, bounds, boxes = None, None, None, None, None
        if arm in ('M2', 'M3', 'M4', 'M5'):
            features = [v['pre'].flatten(0, 1).to(self.device) for v in visuals]
            bounds = [align06b_cell_bounds(*v['pre'].shape[:2], v['content'], self.device) for v in visuals]
            boxes = override
            if arm == 'M2':
                boxes = [align06b_grid_box(r['public']['question']) for r in rows]
            elif arm == 'M5' and boxes is None:
                boxes = [r['gold']['evidence']['bbox'] for r in rows]
            mode = 'fixed' if boxes is not None else 'learned'
            lengths = [len(q) for q in questions]
            n_question = max(lengths)
            question_ids = ids([q+[self.pad]*(n_question-len(q)) for q in questions])
            q = self.embedding(question_ids).detach()
            residual, weights, log_weights = self.evidence(mode, features, bounds, q, ids(lengths), boxes)
        return inputs, visuals, n_prompt, ids(labels) if targets else None, (residual, weights, log_weights, bounds, boxes)

    @contextmanager
    def inject(self, visuals, n_prompt, residual, arm):
        model = self.model.model
        projected = [v['post'].to(self.device) for v in visuals]
        if self.backend == 'medgemma':
            cached = torch.stack(projected)
        else:
            stacks = [torch.cat(layer).to(self.device)
                      for layer in zip(*(v['deep'] for v in visuals), strict=True)]
            cached = tuple(projected), stacks
        original = model.get_image_features
        reads = []

        def cache_read(*_args, **_kwargs):
            reads.append(True)
            return cached

        def add_evidence(_module, _args, embeddings):
            if embeddings.ndim != 3 or embeddings.shape[1] < n_prompt:
                return embeddings
            updated = embeddings.clone()
            updated[:, n_prompt-1] += residual.to(embeddings.dtype)
            return updated

        for adapter in self.adapters.values():
            adapter.enabled = arm != 'M0'
        model.get_image_features = cache_read
        hook = None if residual is None else self.embedding.register_forward_hook(add_evidence)
        try:
            yield
            if len(reads) != 1:
                raise ValueError(f'Expected one full-image feature read, got {len(reads)}')
        finally:
            if hook is not None:
                hook.remove()
            model.get_image_features = original

    def loss(self, rows, arm, grounding_weight):
        inputs, visuals, n_prompt, labels, info = self.pack(rows, True, arm, None)
        residual, _, log_weights, bounds, _ = info
        positions = torch.arange(n_prompt-1, n_prompt-1+labels.shape[1], device=self.device)
        with self.inject(visuals, n_prompt, residual, arm):
            logits = self.model(**inputs, logits_to_keep=positions, use_cache=False).logits
        token_losses = F.cross_entropy(logits.float().flatten(0, 1), labels.flatten(), reduction='none')
        answer = token_losses.reshape_as(labels).sum(1) / labels.ne(-100).sum(1)
        ground = answer.new_zeros(())
        if arm == 'M3' and grounding_weight:
            losses = []
            for row, log_weight, cell in zip(rows, log_weights, bounds, strict=True):
                ref = align06b_mass(cell, row['gold']['evidence']['bbox'])
                positive = ref > 0
                if not torch.any(positive):
                    raise ValueError('Grounding target lies outside all visual cells')
                losses.append(-(ref[positive]/ref.sum()*log_weight[positive]).sum())
            ground = torch.stack(losses).mean()
        return answer.mean()+grounding_weight*ground, answer.mean(), ground

    @torch.inference_mode()
    def generate(self, rows, arm, max_tokens, override=None):
        inputs, visuals, n_prompt, _, info = self.pack(rows, False, arm, override)
        residual, weights, _, bounds, boxes = info
        with self.inject(visuals, n_prompt, residual, arm):
            out = self.model.generate(**inputs, do_sample=False, num_beams=1, use_cache=True,
                    eos_token_id=sorted(self.stops), pad_token_id=self.pad, max_new_tokens=max_tokens)
        suffix = out[:, n_prompt:]
        texts = self.tokenizer.batch_decode(suffix, skip_special_tokens=True)
        results = []
        for i, raw in enumerate(texts):
            peak, predicted, heat = None, None, None
            if weights is not None:
                box = boxes[i] if boxes is not None else None
                if box is not None:
                    peak, predicted = [(box[0]+box[2])/2, (box[1]+box[3])/2], box
                else:
                    peak, predicted = align06b_attention_box(weights[i], bounds[i])
                heat = weights[i].reshape(*visuals[i]['pre'].shape[:2]).cpu().tolist()
            results.append(dict(raw=raw, point=peak, bbox=predicted, attention=heat,
                content=visuals[i]['content'], grid_thw=visuals[i]['grid_thw'],
                stopped=any(token in self.stops for token in suffix[i].tolist()),
                source_sha256=visuals[i]['source_sha256']))
        return results

from collections import defaultdict

from pathlib import Path

import numpy as np

import torch

def align06b_batches(rows, size, seed=None):
    images = defaultdict(list)
    for row in rows:
        images[row['public']['image_id']].append(row)
    stems = sorted(images)
    if seed is not None:
        np.random.default_rng(seed).shuffle(stems)
    ordered = [r for stem in stems for r in images[stem]]
    return [ordered[start:start+size] for start in range(0, len(ordered), size)]

def align06b_save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.partial')
    torch.save(value, temp)
    temp.replace(path)

def align06b_state(vlm, arm):
    return {name: param.detach().cpu().clone() for name, param in vlm.trainable(arm).items()}

def align06b_train(vlm, train, validation, arm, setting, folder, protocol, progress):
    if arm not in ('M1', 'M2', 'M3', 'M4'):
        raise ValueError('Only learned arms use training')
    folder = Path(folder)
    final = folder/'best.pt'
    state_file = folder/'last.pt'
    signature = digest([protocol, arm, setting])
    named = vlm.trainable(arm)
    optimizer = torch.optim.AdamW(named.values(), lr=setting['lr'], weight_decay=.01)
    epoch, offset, seen, total, total_ground, best_score, best_epoch, best_state, history = (
        0, 0, 0, 0., 0., float('inf'), None, None, [])
    if final.is_file():
        best = torch.load(final, map_location='cpu', weights_only=True)
        if best['signature'] != signature:
            raise ValueError(f'Completed adapter protocol differs in {folder}')
        vlm.restore(arm, best['weights'])
        save_json(folder/'training.json', {k: v for k, v in best.items() if k != 'weights'})
        return sha_file(final)
    if state_file.is_file():
        prior = torch.load(state_file, map_location='cpu', weights_only=True)
        if prior['signature'] != signature:
            raise ValueError(f'Checkpoint protocol differs in {folder}')
        vlm.restore(arm, prior['weights'])
        optimizer.load_state_dict(prior['optimizer'])
        epoch, offset, seen, total, total_ground = (
            prior[k] for k in ('epoch', 'offset', 'seen', 'total', 'total_ground'))
        best_score, best_epoch, best_state, history = (
            prior[k] for k in ('best_score', 'best_epoch', 'best_state', 'history'))

    def checkpoint(epoch_index, step):
        align06b_save(state_file, dict(signature=signature, weights=align06b_state(vlm, arm),
            optimizer=optimizer.state_dict(), epoch=epoch_index, offset=step, seen=seen, total=total,
            total_ground=total_ground, best_score=best_score, best_epoch=best_epoch,
            best_state=best_state, history=history))

    val_batches = align06b_batches(validation, setting['microbatch'])
    for epoch_index in range(epoch, setting['epochs']):
        vlm.model.train()
        microbatches = align06b_batches(train, setting['microbatch'], setting['seed']+epoch_index)
        steps = [microbatches[start:start+setting['accumulation']]
                 for start in range(0, len(microbatches), setting['accumulation'])]
        start_at = offset if epoch_index == epoch else 0
        for i in progress(range(start_at, len(steps)), desc=f'{arm} · epoch {epoch_index+1}'):
            torch.manual_seed(setting['seed']+epoch_index*100000+i)
            optimizer.zero_grad(set_to_none=True)
            effective = sum(map(len, steps[i]))
            for batch in steps[i]:
                loss, answer, ground = vlm.loss(batch, arm, setting['grounding_weight'])
                if not torch.isfinite(loss):
                    raise ValueError(f'Non-finite loss in {arm}, epoch {epoch_index+1}, step {i+1}')
                (loss*len(batch)/effective).backward()
                seen += len(batch)
                total += answer.item()*len(batch)
                total_ground += ground.item()*len(batch)
            torch.nn.utils.clip_grad_norm_(named.values(), 1., error_if_nonfinite=True)
            optimizer.step()
            if (i+1) % setting['checkpoint_steps'] == 0:
                checkpoint(epoch_index, i+1)
        vlm.model.eval()
        with torch.inference_mode():
            val_sum = sum(vlm.loss(batch, arm, 0)[1].item()*len(batch) for batch in val_batches)
        val_score = val_sum/len(validation)
        history.append(dict(epoch=epoch_index+1, examples=seen, optimizer_steps=len(steps),
            train_answer_ce=total/seen, train_grounding_ce=total_ground/seen, validation_answer_ce=val_score))
        print(f'{arm} · epoch {epoch_index+1} · validation answer CE {val_score:.4f}', flush=True)
        if np.isfinite(val_score) and val_score < best_score:
            best_score, best_epoch, best_state = val_score, epoch_index+1, align06b_state(vlm, arm)
        offset, seen, total, total_ground = 0, 0, 0., 0.
        checkpoint(epoch_index+1, 0)
    if best_state is None:
        raise ValueError(f'No finite validation checkpoint for {arm}')
    best = dict(signature=signature, weights=best_state, validation_answer_ce=best_score,
                best_epoch=best_epoch, history=history, trainable_parameters=sum(p.numel() for p in named.values()))
    align06b_save(final, best)
    save_json(folder/'training.json', {k: v for k, v in best.items() if k != 'weights'})
    vlm.restore(arm, best_state)
    return sha_file(final)

def align06b_per_patient(predictions, patients):
    image_groups = defaultdict(list)
    by_patient = {p: i for i, p in enumerate(patients)}
    counts = np.zeros((len(patients), 11), dtype=float)
    labels = len(G2_FINDINGS)
    confusion = np.zeros((len(patients), labels, labels+1), dtype=float)
    for r in predictions:
        i = by_patient[r['patient_id']]
        evidence = r['point_hit'] is not None
        counts[i, :8] += (1, r['correct'], evidence, bool(r['point_hit']), r['iou'] or 0,
                         bool(r['joint']), bool(r['joint_iou50']), r['parse_error'] is None)
        preds = r['labels'] or []
        idx = G2_FINDINGS.index(preds[0]) if len(preds) == 1 else labels
        confusion[i, G2_FINDINGS.index(r['target']), idx] += 1
        image_groups[r['image_id']].append(r)
    for group in image_groups.values():
        points = [tuple(r['point']) for r in group if r['point'] is not None]
        switch = (len(points) == len(group) and len(set(points)) == len(group)
                  and all(r['point_hit'] for r in group))
        counts[by_patient[group[0]['patient_id']], 8:] += (1, all(r['correct'] for r in group), switch)
    return counts, confusion

def align06b_metrics(counts, confusion, evidence):
    actual, predicted = confusion.sum(-1), confusion.sum(-2)[..., :-1]
    diagonal = np.diagonal(confusion[..., :-1], axis1=-2, axis2=-1)
    f1s = 2*diagonal/np.maximum(actual+predicted, 1)
    common = np.array([label in ALIGN06B_COMMON for label in G2_FINDINGS])
    support = actual > 0
    with_support = lambda mask: (f1s*mask).sum(-1)/np.maximum(mask.sum(-1), 1)
    ratio = lambda num, den: counts[..., num]/np.maximum(counts[..., den], 1)
    scores = dict(answer_accuracy=ratio(1, 0), macro_f1_all=with_support(support),
        macro_f1_common=with_support(support & common), parse_rate=ratio(7, 0),
        semantic_pair_accuracy=ratio(9, 8))
    if evidence:
        scores.update(pointing_accuracy=ratio(3, 2), mean_iou=ratio(4, 2), joint_accuracy=ratio(5, 2),
                      joint_iou50=ratio(6, 2), region_switching_accuracy=ratio(10, 8))
    return scores

from collections import Counter, defaultdict

from itertools import combinations

from pathlib import Path

import math

import re

import numpy as np

import torch

from torch import nn

import torch.nn.functional as F

def align06c_negatives(rows):
    groups, result = defaultdict(list), {}
    for row in rows:
        groups[row['public']['image_id']].append(row)
    for group in groups.values():
        for row in group:
            gold = row['gold']
            a = gold['evidence']['bbox']
            alternatives = []
            for other in group:
                target = other['gold']
                b = target['evidence']['bbox']
                if (target['answer_class'] != gold['answer_class'] and box_iou(a,b) == 0
                    and (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])):
                    alternatives.append((other['public']['qa_id'], b))
            if alternatives:
                result[row['public']['qa_id']] = sorted(alternatives)
    return result

def align06c_features(vlm, row):
    data = vlm.store.get(row['public']['image_id'])
    bounds = align06b_cell_bounds(*data['pre'].shape[:2], data['content'], vlm.device)
    return data['pre'].flatten(0,1).to(vlm.device).float(), bounds

class Align06cAttention(nn.Module):
    def __init__(self, vision, language, hidden=128):
        super().__init__()
        self.q_in = nn.Linear(language, hidden)
        self.context = nn.GRU(hidden, hidden, batch_first=True, bidirectional=True)
        self.q_out = nn.Linear(2*hidden, hidden)
        self.question_gate = nn.Linear(2*hidden, 1)
        self.vision = nn.Linear(vision+4, hidden)

    def forward(self, features, bounds, tokens):
        tokens = self.context(self.q_in(tokens)[None])[0][0]
        queries = self.q_out(tokens)
        keys = self.vision(torch.cat((F.normalize(features)*math.sqrt(features.shape[-1]), bounds), -1))
        scores = keys @ queries.T / math.sqrt(keys.shape[-1])
        mixture = F.log_softmax(self.question_gate(tokens).squeeze(-1), dim=0)
        related = (scores + mixture).logsumexp(-1)
        return related, F.log_softmax(related.masked_fill(align06b_mass(bounds) == 0, -torch.inf), dim=0)

def align06c_attention(head, vlm, row, masked=None):
    text = row['public']['question']
    if masked=='anchor':
        text=re.sub(r'((?:above|below) the ).+?( in this radiograph\?)', r'\g<1>X\g<2>', text)
    elif masked:
        text = re.sub(rf'({masked} )\d', r'\g<1>X', text)
    token_ids = vlm.tokenizer(text, add_special_tokens=False).input_ids
    ids = torch.tensor(token_ids, device=vlm.device)
    features, bounds = align06c_features(vlm,row)
    return head(features, bounds, vlm.embedding(ids).detach().float()), bounds

def align06c_alignment_loss(head, vlm, row, negatives, weight, margin):
    (scores, logp), bounds = align06c_attention(head,vlm,row)
    def overlap(box):
        overlap = align06b_mass(bounds,box)
        return overlap/overlap.sum().clamp_min(1e-12)
    mass = overlap(row['gold']['evidence']['bbox'])
    active = mass > 0
    pointing = -(logp[active]*mass[active]).sum()
    peers = negatives.get(row['public']['qa_id'], [])
    penalty = pointing.new_zeros(())
    if peers and weight:
        pos = mass @ scores
        neg = torch.stack([overlap(box) @ scores for _,box in peers])
        penalty = torch.relu(margin - pos + neg).mean()
    return pointing+weight*penalty, pointing, penalty

def align06c_train_head(vlm, head, train, validation, config, path, progress):
    path = Path(path)
    signature = digest(config)
    if (path/'best.pt').is_file():
        final = torch.load(path/'best.pt', weights_only=True,map_location='cpu')
        if final['signature'] != signature:
            raise ValueError('Alignment checkpoint protocol changed')
        head.load_state_dict(final['head'])
        return final
    optimizer = torch.optim.AdamW(head.parameters(), lr=config['lr'])
    positives = align06c_negatives(train)
    history, best, start = [], None, 0
    prior = path/'last.pt'
    if prior.is_file():
        state = torch.load(prior,weights_only=True,map_location='cpu')
        if state['signature'] != signature:
            raise ValueError('Alignment checkpoint protocol changed')
        head.load_state_dict(state['head'])
        optimizer.load_state_dict(state['optimizer'])
        history,best,start = state['history'],state['best'],len(state['history'])
    for ep in range(start,config['epochs']):
        head.train()
        loss_items = []
        for group in progress(align06b_batches(train,config['batch'],config['seed']+ep),desc=f'Alignment epoch {ep+1}'):
            optimizer.zero_grad(set_to_none=True)
            losses = torch.stack([torch.stack(align06c_alignment_loss(head,vlm,row,positives,
                        config['contrastive'],config['margin'])) for row in group])
            loss = losses[:,0].mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            loss_items.extend(losses.detach().cpu().tolist())
        head.eval()
        with torch.inference_mode():
            val = align06c_ground(vlm, head, validation, 'learned')
            metric = align06c_ground_metrics(val)
        summary = dict(epoch=ep+1, loss=np.mean(loss_items,axis=0).tolist(), validation=metric)
        history.append(summary)
        score = [metric['region_switching'],metric['pointing_accuracy'],metric['target_mass']]
        if best is None or score > best['score']:
            best = dict(signature=signature,head={k:v.detach().cpu().clone() for k,v in head.state_dict().items()},
                        score=score, selected_epoch=ep+1)
        align06b_save(prior,dict(signature=signature,head=head.state_dict(),optimizer=optimizer.state_dict(),
                               history=history,best=best))
    final = dict(best, history=history, contrastive_questions=len(positives))
    align06b_save(path/'best.pt', final)
    head.load_state_dict(final['head'])
    return final

def align06c_weights(vlm, head, row, method, box=None):
    if method == 'learned':
        (_, logp), bounds = align06c_attention(head,vlm,row)
        return logp.exp(), bounds
    _, bounds = align06c_features(vlm,row)
    if method == 'zero':
        return None, bounds
    if method == 'grid':
        box = align06b_grid_box(row['public']['question'])
    weight = align06b_mass(bounds,box)
    return weight/weight.sum().clamp_min(1e-12), bounds

def align06c_ground(vlm, head, rows, method, masks=False):
    scored = []
    hard = align06c_negatives(rows)
    for row in rows:
        weights,bounds = align06c_weights(vlm,head,row,method)
        gold,public = row['gold'],row['public']
        box = gold['evidence']['bbox']
        peak,predicted = align06b_attention_box(weights,bounds)
        relative=public.get('level')=='L2'
        cell = None if relative else align06b_grid_box(public['question'])
        if method=='grid':
            peak,predicted=[(cell[0]+cell[2])/2,(cell[1]+cell[3])/2],cell
        def inside(p,b):
            return b[0]<=p[0]<=b[2] and b[1]<=p[1]<=b[3]
        def region_mass(b):
            return float(weights @ (align06b_mass(bounds,b)/align06b_mass(bounds).clamp_min(1e-12)))
        target=region_mass(box)
        others=[region_mass(b) for _,b in hard.get(public['qa_id'],[])]
        sensitivities={}
        if masks and method=='learned':
            for field in (('anchor',) if relative else ('row','column')):
                (_, masked),_ = align06c_attention(head,vlm,row,field)
                sensitivities[f'{field}_masked_tv']=float((weights-masked.exp()).abs().sum()/2)
        scored.append(dict(qa_id=public['qa_id'],image_id=public['image_id'],patient_id=gold['patient_id'],
            point=peak, bbox=predicted, pointing=inside(peak,box), cell_hit=None if relative else inside(peak,cell),
            iou=box_iou(predicted,box), target_mass=target, negative_rank=None if not others else target>max(others),
            heat=weights.cpu().tolist(), **sensitivities))
    return scored

def align06c_ground_metrics(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r['image_id']].append(r)
    pairs=[g for g in groups.values() if len(g)>1]
    def average(field):
        values=[r[field] for r in rows if r.get(field) is not None]
        return float(np.mean(values)) if values else None
    pair_tv = [float(np.abs(np.asarray(a['heat'])-np.asarray(b['heat'])).sum()/2)
               for g in pairs for a,b in combinations(g,2)]
    return dict(n=len(rows), paired_images=len(pairs), pointing_accuracy=average('pointing'),
        cell_accuracy=average('cell_hit'), target_mass=average('target_mass'), mean_iou=average('iou'),
        negative_rank_accuracy=average('negative_rank'), row_masked_tv=average('row_masked_tv'),
        column_masked_tv=average('column_masked_tv'),
        anchor_masked_tv=average('anchor_masked_tv'),
        pair_attention_tv=float(np.mean(pair_tv)) if pair_tv else None,
        region_switching=float(np.mean([all(r['pointing'] for r in g)
                        and len({tuple(r['point']) for r in g})==len(g) for g in pairs])) if pairs else 0.)

import json

import math

import re

from collections import Counter, defaultdict

from itertools import combinations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

MR054_ALIASES = {
    'boneanomaly': ('boneanomaly','bone anomaly','osseous anomaly','bony anomaly','bone deformity'),
    'bonelesion': ('bonelesion','bone lesion','osseous lesion','bony lesion','lytic lesion','bone cyst'),
    'foreignbody': ('foreignbody','foreign body','foreign object'),
    'fracture': ('fracture','fractures','fracture line','osseous break','cortical break','cortical disruption'),
    'metal': ('metal','metallic hardware','orthopedic hardware','orthopaedic hardware','fixation hardware',
              'metal implant','metallic implant','fixation plate','kirschner wire','k wire','surgical screw'),
    'periostealreaction': ('periostealreaction','periosteal reaction','periosteal new bone','periosteal elevation','healing callus'),
    'pronatorsign': ('pronatorsign','pronator sign','pronator quadratus sign','pronator fat pad sign',
                    'pronator fat stripe sign','displaced pronator fat pad'),
    'softtissue': ('softtissue','soft tissue swelling','soft tissue edema','soft tissue oedema'),
}

def mr054_natural(raw):
    # Freeze the English lexicon and simple clause-level negation before seeing model answers.
    clauses = re.split(r'[.!?;\n]|\b(?:but|however|although|whereas)\b',str(raw).lower())
    positives,negated = set(),set()
    for clause in clauses:
        normalized = re.sub(r'[_-]',' ',clause)
        for label,aliases in MR054_ALIASES.items():
            for alias in aliases:
                for match in re.finditer(r'\b'+re.escape(alias)+r'\b',normalized):
                    prefix = normalized[:match.start()].rsplit(',',1)[-1]
                    suffix = normalized[match.end():]
                    negative = re.search(r'\b(no|without|negative for|absence of|no evidence of)\b[^.,;]*$',prefix)
                    absent = re.match(r'\s+(is|are)\s+(absent|not (seen|visible|present))\b',suffix)
                    (negated if negative or absent else positives).add(label)
    answer = sorted(positives-negated)
    recognized = bool(answer or negated or any(re.search(
        r'\b(no (visible |obvious )?(abnormality|abnormal findings?)|within normal limits)\b',c) for c in clauses))
    if positives&negated:
        return dict(valid=False,answer=None,bbox=[],parse_error='conflicting_natural_mentions')
    return dict(valid=recognized,answer=answer if recognized else None,bbox=[],
                parse_error=None if recognized else 'unmapped_natural_response')

from contextlib import contextmanager

import json

from pathlib import Path

import numpy as np

import torch

from torch import nn

import torch.nn.functional as F

class Align06cFusion(nn.Module):
    def __init__(self, vlm, style, width):
        super().__init__()
        self.vlm, self.style = vlm, style
        language = vlm.embedding.weight.shape[-1]
        if style in ('F1','F2'):
            self.region = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,language))
            self.gate = nn.Parameter(torch.tensor(-2.))
            if style=='F2':
                excluded={vlm.pad,vlm.image_token,*vlm.stops}
                tokens=vlm.tokenizer('Evidence',add_special_tokens=False).input_ids
                self.slot_token=next(token for token in tokens+[vlm.tokenizer.unk_token_id]
                                     if token is not None and token not in excluded)
        elif style=='F3':
            self.gate = nn.Parameter(torch.full((language,),-2.))
        else:
            raise ValueError('Unknown fusion style')
        self.to(vlm.device)

    @property
    def model(self):
        return self.vlm.model

    def trainable(self, _arm):
        return dict(self.named_parameters())

    def restore(self, _arm, state):
        self.load_state_dict(state)

    @contextmanager
    def prepared(self, rows, targets, method, head=None, wrong=None):
        vlm = self.vlm
        inputs, visuals, n_prompt, labels, _ = vlm.pack(rows,targets,'M1',None)
        projected, blocks, weights = [], [], []
        for i,row in enumerate(rows):
            if method=='correct':
                box=row['gold']['evidence']['bbox']
            elif method=='wrong':
                box=wrong[row['public']['qa_id']][0][1]
            else:
                box=None
            weight,bounds=align06c_weights(vlm,head,row,method,box)
            weights.append((weight,bounds))
            record=visuals[i]
            projected.append(record)
            if self.style=='F3':
                if weight is not None:
                    if vlm.backend=='medgemma':
                        side=int(len(record['post'])**.5)
                        gh,gw=side,side
                    else:
                        merge=vlm.processor.image_processor.merge_size
                        gh,gw=(g//merge for g in record['grid_thw'][1:])
                    mask=F.interpolate(weight.reshape(1,1,*record['pre'].shape[:2]), size=(gh,gw), mode='area').flatten()
                    gain=1+(mask/mask.max().clamp_min(1e-12))[:,None]*self.gate.sigmoid()[None]
                    def scale(feature):
                        return (feature.to(vlm.device).float()*gain).to(torch.bfloat16)
                    projected[-1]=dict(record,post=scale(record['post']), deep=[scale(d) for d in record['deep']])
                continue
            if weight is None:
                count=1 if self.style=='F1' else 4
                blocks.append(torch.zeros(count,vlm.embedding.weight.shape[-1],device=vlm.device))
                continue
            features,_=align06c_features(vlm,row)
            pooled=weight @ features
            if self.style=='F1':
                regional=pooled[None]
            else:
                centers=(bounds[:,:2]+bounds[:,2:])/2
                center=weight @ centers
                left=centers[:,0]<center[0]
                top=centers[:,1]<center[1]
                grouped=torch.stack([weight*m for m in (left&top,~left&top,left&~top,~left&~top)])
                denominator=grouped.sum(1,keepdim=True)
                regional=torch.where(denominator>0,(grouped @ features)/denominator.clamp_min(1e-12),pooled)
            blocks.append(self.region(regional)*self.gate.sigmoid())
        residual=None
        handle=None
        if self.style=='F1':
            residual=torch.stack(blocks).squeeze(1)
        elif self.style=='F2':
            block=torch.stack(blocks)
            slots=block.shape[1]
            for key,value in [('input_ids',self.slot_token),('attention_mask',1),('token_type_ids',0)]:
                if key in inputs:
                    tensor=inputs[key]
                    inputs[key]=torch.cat((tensor[:,:n_prompt],tensor.new_full((len(rows),slots),value),tensor[:,n_prompt:]),1)
            start=n_prompt
            n_prompt+=slots
            def inject_tokens(_module, _args, embeddings):
                if embeddings.ndim!=3 or embeddings.shape[1]<n_prompt:
                    return embeddings
                embeddings=embeddings.clone()
                embeddings[:,start:n_prompt]=block.to(embeddings.dtype)
                return embeddings
            handle=vlm.embedding.register_forward_hook(inject_tokens)
        try:
            with vlm.inject(projected,n_prompt,residual,'M1'):
                yield inputs,n_prompt,labels,weights
        finally:
            if handle is not None:
                handle.remove()

    def loss(self, rows, _arm, _grounding):
        loss=self.answer_loss(rows,'correct')
        return loss,loss,loss.new_zeros(())

    def answer_loss(self, rows, method, head=None):
        with self.prepared(rows,True,method,head) as (inputs,n_prompt,labels,_):
            positions=torch.arange(n_prompt-1,n_prompt-1+labels.shape[1],device=self.vlm.device)
            logits=self.model(**inputs,logits_to_keep=positions,use_cache=False).logits
        losses=F.cross_entropy(logits.float().flatten(0,1),labels.flatten(),reduction='none')
        return (losses.reshape_as(labels).sum(1)/labels.ne(-100).sum(1)).mean()

    @torch.inference_mode()
    def generate(self, rows, method, max_tokens, head=None, wrong=None):
        with self.prepared(rows,False,method,head,wrong) as (inputs,n_prompt,_,regions):
            output=self.model.generate(**inputs,eos_token_id=sorted(self.vlm.stops),pad_token_id=self.vlm.pad,
                do_sample=False,num_beams=1,use_cache=True,max_new_tokens=max_tokens)
        text=self.vlm.tokenizer.batch_decode(output[:,n_prompt:],skip_special_tokens=True)
        scored=[]
        for row,raw,(weights,bounds) in zip(rows,text,regions,strict=True):
            if method=='learned':
                point,box=align06b_attention_box(weights,bounds)
            elif method in ('correct','wrong','grid'):
                if method=='correct':
                    box=row['gold']['evidence']['bbox']
                elif method=='wrong':
                    box=wrong[row['public']['qa_id']][0][1]
                else:
                    box=align06b_grid_box(row['public']['question'])
                point=[(box[0]+box[2])/2,(box[1]+box[3])/2]
            else:
                point,box=None,None
            scored.append(dict(raw=raw,point=point,bbox=box,
                injected_wrong_qa_id=wrong[row['public']['qa_id']][0][0] if method=='wrong' else None))
        return scored

class Align06cJoint(nn.Module):
    def __init__(self, fusion, head, negatives, contrastive_weight):
        super().__init__()
        self.fusion,self.head=fusion,head
        self.negatives,self.contrastive_weight=negatives,contrastive_weight

    @property
    def model(self):
        return self.fusion.model

    def trainable(self, _arm):
        return dict(self.named_parameters())

    def restore(self, _arm, state):
        self.load_state_dict(state)

    def loss(self, rows, _arm, grounding):
        answer=self.fusion.answer_loss(rows,'learned',self.head)
        if not grounding:
            return answer,answer,answer.new_zeros(())
        loss,rank=[],[]
        for row in rows:
            _, target, contrast = align06c_alignment_loss(self.head,self.fusion.vlm,row,self.negatives,
                                                        self.contrastive_weight,.2)
            loss.append(target)
            rank.append(contrast)
        ground=torch.stack(loss).mean()
        return answer+grounding*ground+self.contrastive_weight*torch.stack(rank).mean(),answer,ground

def align06c_score(item,prediction,label=None):
    public,gold=item['public'],item['gold']
    box=gold['evidence']['bbox']
    point=prediction['point']
    proposed=prediction['bbox']
    if label is None:
        parsed=mr054_natural(prediction['raw'])
        labels=parsed['answer'] if parsed['valid'] else None
        error=parsed['parse_error']
    else:
        labels,error=[label],None
    correct=labels==[gold['answer_class']]
    hit=None if point is None else box[0]<=point[0]<=box[2] and box[1]<=point[1]<=box[3]
    iou=None if proposed is None else box_iou(proposed,box)
    return dict(prediction,qa_id=public['qa_id'],image_id=public['image_id'],patient_id=gold['patient_id'],
        target=gold['answer_class'],gold_bbox=box,labels=labels,correct=correct,point_hit=hit,iou=iou,
        joint=None if hit is None else correct and hit, joint_iou50=None if iou is None else correct and iou>=.5,
        parse_error=error,diagnosis_uncertain=gold['diagnosis_uncertain'])

def align06c_eval(rows, infer, size, path, protocol, progress):
    path=Path(path)
    seal=path.with_suffix('.seal.json')
    signature=digest([protocol,rows,size])
    if seal.is_file():
        if json.loads(seal.read_text(encoding='utf-8')) != dict(signature=signature,sha256=sha_file(path)):
            raise ValueError(f'Prediction protocol changed at {path}')
        return read_lines(path)

    def predict(chunk):
        try:
            return infer(chunk)
        except torch.cuda.OutOfMemoryError:
            if len(chunk)==1:
                raise
        torch.cuda.empty_cache()
        pivot=len(chunk)//2
        return predict(chunk[:pivot])+predict(chunk[pivot:])

    result=[]
    for chunk in progress(align06b_batches(rows,size),desc=path.stem):
        result.extend(align06c_score(item,output) for item,output in zip(chunk,predict(chunk),strict=True))
    save_lines(path,result)
    save_json(seal,dict(signature=signature,sha256=sha_file(path)))
    return result

def align06c_reports(predictions, comparisons, seed, repeats):
    summary,paired,classes=[],[],[]

    def sufficient(rows, patients):
        counts,cm=align06b_per_patient(rows,patients)
        joint=np.zeros((len(patients),2))
        index={p:i for i,p in enumerate(patients)}
        images={}
        for row in rows:
            images.setdefault(row['image_id'],[]).append(row)
        for group in images.values():
            if len(group)>1 and all(r['joint'] is not None for r in group):
                joint[index[group[0]['patient_id']]] += [1,all(r['joint'] for r in group)]
        return np.column_stack((counts,joint)),cm

    def metrics(counts,cm,evidence,paired_evidence):
        result=align06b_metrics(counts,cm,evidence)
        if paired_evidence:
            result['paired_joint_accuracy']=counts[...,12]/np.maximum(1,counts[...,11])
        return result

    for name,rows in predictions.items():
        people=sorted({r['patient_id'] for r in rows})
        counts,cm=sufficient(rows,people)
        overall=counts.sum(0)
        table=cm.sum(0)
        scores=metrics(overall,table,bool(overall[2]),bool(overall[11]))
        summary.append(dict(arm=name,n_qa=len(rows),n_patients=len(people),n_images=int(overall[8]),
                            **{k:float(v) for k,v in scores.items()}))
        for i,label in enumerate(G2_FINDINGS):
            support=table[i].sum()
            classes.append(dict(arm=name,finding=label,support=int(support),
                                recall=float(table[i,i]/support) if support else None))
    for left,right in comparisons:
        a,b=predictions[left],predictions[right]
        ids={r['qa_id'] for r in a}&{r['qa_id'] for r in b}
        if not ids:
            continue
        a=[r for r in a if r['qa_id'] in ids]
        b=[r for r in b if r['qa_id'] in ids]
        # Keep complete image groups because pair accuracy is an image-level metric.
        if len(a)!=len(ids) or len(b)!=len(ids):
            raise ValueError('Duplicate QA in paired report')
        patients=sorted({r['patient_id'] for r in a})
        rng=np.random.default_rng(seed)
        sample=rng.multinomial(len(patients),np.full(len(patients),1/len(patients)),size=repeats)
        def stats(rows):
            counts,cm=sufficient(rows,patients)
            count=counts.sum(0)
            evidence, paired_evidence=bool(count[2]),bool(count[11])
            table=cm.sum(0)
            bootstrap=(sample @ cm.reshape(len(patients),-1)).reshape(len(sample),*table.shape)
            return metrics(count,table,evidence,paired_evidence),metrics(sample@counts,bootstrap,evidence,paired_evidence)
        real_a,boot_a=stats(a)
        real_b,boot_b=stats(b)
        map_a={r['qa_id']:r for r in a}
        map_b={r['qa_id']:r for r in b}
        changed=sum(map_a[i]['labels']!=map_b[i]['labels'] for i in ids)/len(ids)
        for metric in sorted(real_a.keys() & real_b.keys()):
            lo,hi=np.quantile(boot_a[metric]-boot_b[metric],[.025,.975])
            paired.append(dict(arm=left,reference=right,metric=metric,delta=float(real_a[metric]-real_b[metric]),
                ci_lower=float(lo),ci_upper=float(hi),answer_change_rate=changed,matched_qa=len(ids),patients=len(patients)))
    return dict(metrics=summary,paired_contrasts=paired,per_class=classes)

from contextlib import contextmanager

import random

import torch

class Sem06dFusion(Align06cFusion):
    @contextmanager
    def prepared(self, rows, targets, method, head=None, wrong=None):
        if method=='random':
            with super().prepared(rows,targets,'wrong',head,wrong) as prepared:
                yield prepared
            return
        if method!='mean':
            with super().prepared(rows,targets,method,head,wrong) as prepared:
                yield prepared
            return
        # Keep exactly the same four attended positions as F2 and inject the
        # pooled whole-image embedding into each of them.
        if self.style!='F2':
            raise ValueError('Mean intervention is defined for F2')
        vlm=self.vlm
        means=[]
        for row in rows:
            features,bounds=align06c_features(vlm,row)
            area=align06b_mass(bounds)
            means.append((area/area.sum()) @ features)
        token=(self.region(torch.stack(means))*self.gate.sigmoid())[:,None]
        with super().prepared(rows,targets,'zero',head) as prepared:
            _,n_prompt,_,_=prepared
            def overwrite(_module,_args,embeddings):
                if embeddings.ndim!=3 or embeddings.shape[1]<n_prompt:
                    return embeddings
                embeddings=embeddings.clone()
                embeddings[:,n_prompt-4:n_prompt]=token.to(embeddings.dtype)
                return embeddings
            handle=vlm.embedding.register_forward_hook(overwrite)
            try:
                yield prepared
            finally:
                handle.remove()

    @torch.inference_mode()
    def generate(self,rows,method,max_tokens,head=None,wrong=None):
        vlm=self.vlm
        if method=='none':
            return [dict(p,answer_empty=not p['raw'].strip()) for p in vlm.generate(rows,'M1',max_tokens)]
        with self.prepared(rows,False,method,head,wrong) as (inputs,n_prompt,_,regions):
            output=self.model.generate(**inputs,eos_token_id=sorted(vlm.stops),pad_token_id=vlm.pad,
                do_sample=False,num_beams=1,use_cache=True,max_new_tokens=max_tokens)
        token_ids=output[:,n_prompt:]
        answers=vlm.tokenizer.batch_decode(token_ids,skip_special_tokens=True)
        reports=[]
        for row,answer,(weights,bounds),tokens in zip(rows,answers,regions,token_ids,strict=True):
            point,box,alternative=None,None,None
            public=row['public']
            if method=='learned':
                point,box=align06b_attention_box(weights,bounds)
            elif method=='correct':
                box=row['gold']['evidence']['bbox']
            elif method in ('wrong','random'):
                alternative,box=wrong[public['qa_id']][0]
            elif method=='grid':
                box=align06b_grid_box(public['question'])
            if box is not None and point is None:
                point=[(box[0]+box[2])/2,(box[1]+box[3])/2]
            reports.append(dict(raw=answer,point=point,bbox=box,answer_empty=not answer.strip(),
                 injected_wrong_qa_id=alternative,ended=any(i in vlm.stops for i in tokens.tolist())))
        return reports

from collections import Counter, defaultdict

import re

import torch

def sem06e_question_key(row):
    q,g=row['public'],row['gold']
    match=re.fullmatch(r'What finding is directly (above|below|to the left of|to the right of) the (.+) (?:in this|on the displayed) radiograph\?',q['question'])
    if match is None:
        raise ValueError(f'Unrecognized frozen L2 question {q["qa_id"]}')
    relation,word=match.groups()
    labels={value:key for key,value in G2_NAMES.items()}
    anchor=labels[word]
    if g['relation']!=relation or q.get('anchor_finding',anchor)!=anchor:
        raise ValueError(f'Anchor or relation disagrees with prompt {q["qa_id"]}')
    return anchor,relation

def sem06e_evidence_roles(source,rows):
    """Resolve the published anchor ID and choose only genuinely unrelated ROIs."""
    anchors,wrong={},{}
    for row in rows:
        q,g=row['public'],row['gold']
        ann=source.all_annotation(q['image_id'])
        if ann['annotation_sha256']!=g['annotation_sha256'] or ann['size']!=g['image_size']:
            raise ValueError(f'Annotation changed for {q["qa_id"]}')
        width,height=ann['size']
        objects={o['annotation_id']:dict(o,bbox=[v/(width if i%2==0 else height)
                    for i,v in enumerate(o['bbox_native'])]) for o in ann['clinical_objects']}
        target=objects[g['evidence']['annotation_id']]
        anchor_id=g.get('anchor_annotation_id') or g.get('anchor_evidence',{}).get('annotation_id')
        anchor=objects[anchor_id]
        if (target['bbox']!=g['evidence']['bbox'] or target['class_name']!=g['answer_class']
            or anchor['class_name']!=sem06e_question_key(row)[0]
            or (g.get('anchor_evidence') and anchor['bbox']!=g['anchor_evidence']['bbox'])):
            raise ValueError(f'Published evidence geometry or label disagrees for {q["qa_id"]}')
        anchors[q['qa_id']]=[(anchor_id,anchor['bbox'])]
        peers=[obj for obj in objects.values() if obj['class_name'] not in (target['class_name'],anchor['class_name'])
               and box_iou(obj['bbox'],target['bbox'])==0 and box_iou(obj['bbox'],anchor['bbox'])==0]
        if peers:
            def order(obj):
                a=obj['bbox']
                b=target['bbox']
                return (abs((a[2]-a[0])*(a[3]-a[1])-(b[2]-b[0])*(b[3]-b[1])),obj['annotation_id'])
            donor=min(peers,key=order)
            wrong[q['qa_id']]=[(donor['annotation_id'],donor['bbox'])]
    return anchors,wrong

class Sem06eJoint(Align06cJoint):
    """Train the same decoder LoRA as B1 alongside the original F2 and alignment."""
    def trainable(self, arm):
        return super().trainable(arm) | {
            f'decoder.{key}': value for key,value in self.fusion.vlm.trainable('M1').items()
        }

    def restore(self, arm, state):
        named=self.trainable(arm)
        if named.keys()!=state.keys():
            raise ValueError('06E joint checkpoint parameter names differ')
        with torch.no_grad():
            for key,param in named.items():
                param.copy_(state[key])

def sem06e_report(results,comparisons,seed,repeats,items):
    """Use complete distinct-finding image groups for multi-question metrics."""
    fields={'semantic_pair_accuracy','region_switching_accuracy','paired_joint_accuracy'}
    grouped=defaultdict(list)
    for row in items:
        grouped[row['public']['image_id']].append(row)
    expected=[{r['public']['qa_id'] for r in group} for group in grouped.values()
              if len({r['gold']['answer_class'] for r in group})>1]
    summaries=align06c_reports(results,comparisons,seed,repeats)
    available={arm:{p['qa_id'] for p in records} for arm,records in results.items()}
    for name,table in summaries.items():
        summaries[name]=[{k:v for k,v in r.items() if k not in fields}
                         for r in table if r.get('metric') not in fields]
    paired_metrics=[]
    paired_contrasts=[]
    for arm,records in results.items():
        ids=set().union(*(g for g in expected if g<=available[arm]))
        if ids:
            report=align06c_reports({arm:[r for r in records if r['qa_id'] in ids]},[],seed,repeats)
            paired_metrics.extend(report['metrics'])
    for a,b in comparisons:
        common=available[a]&available[b]
        ids=set().union(*(g for g in expected if g<=common))
        if ids:
            report=align06c_reports({arm:[r for r in results[arm] if r['qa_id'] in ids] for arm in (a,b)},
                                    [(a,b)],seed,repeats)
            paired_contrasts.extend(r for r in report['paired_contrasts'] if r['metric'] in fields)
    return summaries | {'paired_images_metrics':paired_metrics,'paired_images_contrasts':paired_contrasts}

from collections import Counter, defaultdict

from contextlib import contextmanager

import math

import torch

import torch.nn.functional as F

ROLES06F_VERSION = 'single-view-anchor-relation-target-grounding-06f'

def roles06f_pairs(items):
    groups=defaultdict(list)
    for r in items:
        groups[sem06e_question_key(r)].append(r)
    donors=Counter()
    matches=[]
    for (anchor,relation),group in sorted(groups.items()):
        for source in sorted(group,key=lambda r:r['public']['qa_id']):
            p,g=source['public'],source['gold']
            candidates=[r for r in group if r['gold']['answer_class']!=g['answer_class']
                        and r['gold']['patient_id']!=g['patient_id'] and r['public']['image_id']!=p['image_id']]
            if not candidates:
                continue
            donor=min(candidates,key=lambda r:(donors[r['public']['qa_id']],r['public']['qa_id']))
            dq,dg=donor['public'],donor['gold']
            donors[dq['qa_id']]+=1
            pair=digest([ROLES06F_VERSION,p['qa_id'],dq['qa_id']])
            # Retain the exact source question. Only the image and its scoring gold come from the donor.
            swapped=dict(public=dict(p,qa_id=pair,image_id=dq['image_id']),
                         gold=dict(dg,qa_id=pair))
            matches.append(dict(pair_id=pair,source_qa_id=p['qa_id'],donor_qa_id=dq['qa_id'],
                anchor=anchor,relation=relation,source=source,swapped=swapped))
    return matches

def roles06f_swap_details(pairs,original,swapped,original_probs=None,swapped_probs=None):
    left={r['qa_id']:r for r in original}
    right={r['qa_id']:r for r in swapped}
    output=[]
    for record in pairs:
        source,donor=left[record['source_qa_id']],right[record['pair_id']]
        row=dict(pair_id=record['pair_id'],source_qa=record['source_qa_id'],donor_qa=record['donor_qa_id'],
            source_image=source['image_id'],donor_image=donor['image_id'],anchor=record['anchor'],
            relation=record['relation'],source_target=source['target'],donor_target=donor['target'],
            source_correct=source['correct'],donor_correct=donor['correct'],
            answer_changed=bool(source['labels'] and donor['labels'] and source['labels']!=donor['labels']),
            both_answers_correct=source['correct'] and donor['correct'],
            donor_pointing=donor['point_hit'],source_pointing=source['point_hit'],
            both_points_correct=None if donor['point_hit'] is None else bool(source['point_hit'] and donor['point_hit']))
        if donor['point'] is not None and source['point'] is not None:
            row['point_distance']=math.dist(source['point'],donor['point'])
        if original_probs is not None:
            for prefix,record_id,probs in [('source',record['source_qa_id'],original_probs),
                                          ('donor',record['pair_id'],swapped_probs)]:
                learned,correct=probs[record_id]
                row[f'{prefix}_learned_logp']=learned
                row[f'{prefix}_oracle_logp']=correct
                row[f'{prefix}_oracle_logp_gain']=correct-learned
                row[f'{prefix}_oracle_probability_gain']=math.exp(correct)-math.exp(learned)
        output.append(row)
    return output

from collections import Counter, defaultdict

from pathlib import Path

import json

SHARED_EVIDENCE_SPLITS=('train','validation','test')

def shared_evidence_validate(levels,splits,swaps):
    ids=set()
    for level,size in [('L1',(1920,118,83)),('L2',(413,70,31))]:
        rows=levels[level]
        counts=Counter(r['public']['split'] for r in rows)
        if tuple(counts[s] for s in SHARED_EVIDENCE_SPLITS)!=size or sum(size)!=len(rows):
            raise ValueError(f'Unexpected {level} cohort counts')
        for r in rows:
            q,g=r['public'],r['gold']
            if (q['qa_id'] in ids or q['qa_id']!=g['qa_id'] or q['image_id']!=g['image_id']
                or q['split']!=g['split'] or splits.get(g['patient_id'])!=q['split']
                or G2_NAMES.get(g['answer_class'])!=g['answer_text']):
                raise ValueError(f'Corrupt or leaking QA {q["qa_id"]}')
            ids.add(q['qa_id'])
    held=[r for r in levels['L2'] if r['public']['split']=='test']
    if len(swaps)!=19 or digest(swaps)!=digest(roles06f_pairs(held)):
        raise ValueError('Image swap cohort differs from the exact 06F 19 pairs')

def shared_evidence_verify_archive(source,levels):
    for r in levels['L1']:
        q,g=r['public'],r['gold']
        ann=source.all_annotation(q['image_id'])
        if ann['annotation_sha256']!=g['annotation_sha256'] or ann['size']!=g['image_size']:
            raise ValueError(f'Native annotation differs for {q["qa_id"]}')
        object_id=g['evidence']['annotation_id']
        entry=next((obj for obj in ann['clinical_objects'] if obj['annotation_id']==object_id),None)
        if entry is None or entry['class_name']!=g['answer_class'] or entry['bbox_native']!=g['evidence']['bbox_native']:
            raise ValueError(f'Published evidence differs for {q["qa_id"]}')
    sem06e_evidence_roles(source,levels['L2'])

from contextlib import contextmanager

from pathlib import Path

import time

import torch

import torch.nn.functional as F

RANK06G_FAMILIES={'G0':(), 'G1':(), 'G2':('P1',), 'G3':('P1','P2')}

def rank06g_with_answer(row,text):
    return dict(public=row['public'],gold=dict(row['gold'],answer_text=text))

def rank06g_token_scores(logits,labels):
    losses=F.cross_entropy(logits.float().flatten(0,1),labels.flatten(),reduction='none').reshape_as(labels)
    length=labels.ne(-100).sum(1)
    if (length<2).any():
        raise ValueError('Canonical answer requires text plus end-of-turn token')
    token_mask=torch.arange(labels.shape[1],device=labels.device)[None,:]<length[:,None]-1
    return losses.sum(1)/length, -(losses*token_mask).sum(1)/(length-1)

def rank06g_input(vlm,joint,rows,method='learned',boxes=None):
    if joint is not None and method!='none':
        with joint.fusion.prepared(rows,True,method,joint.head,boxes) as (inputs,offset,labels,_):
            yield inputs,offset,labels
    else:
        inputs,visuals,offset,labels,_=vlm.pack(rows,True,'M1',None)
        with vlm.inject(visuals,offset,None,'M1'):
            yield inputs,offset,labels

def rank06g_scores(vlm,joint,rows,method='learned',boxes=None):
    with rank06g_input(vlm,joint,rows,method,boxes) as (inputs,offset,labels):
        positions=torch.arange(offset-1,offset-1+labels.shape[1],device=vlm.device)
        logits=vlm.model(**inputs,logits_to_keep=positions,use_cache=False).logits
    return rank06g_token_scores(logits,labels)

def rank06g_batch(vlm,joint,rows,plans,denominators,step_size,setting):
    expanded=list(rows)
    mappings={name:[] for name in denominators}
    for index,row in enumerate(rows):
        key=row['public']['qa_id']
        seen={}
        for family in denominators:
            peer=plans[family].get(key)
            if peer is None:
                continue
            text=peer['competing_text']
            if text not in seen:
                seen[text]=len(expanded)
                expanded.append(rank06g_with_answer(row,text))
            mappings[family].append((index,seen[text]))
    # Candidate sequences share one forward and one question/image/evidence input.
    answer,scores=rank06g_scores(vlm,joint,expanded)
    vqa=answer[:len(rows)].sum()/step_size
    ground=vqa.new_zeros(())
    if joint is not None:
        ground=torch.stack([align06c_alignment_loss(joint.head,vlm,row,{},0.,.2)[1]
                            for row in rows]).sum()/step_size
    rank=vqa.new_zeros(())
    summaries={}
    for family,mapping in mappings.items():
        if not mapping:
            continue
        pairs=torch.tensor(mapping,device=vlm.device)
        pos,neg=scores[pairs[:,0]],scores[pairs[:,1]]
        hinge=(setting['margin']-pos+neg).relu()
        rank=rank+hinge.sum()/(denominators[family]*len(denominators))
        summaries[family]=(len(mapping),float(hinge.detach().sum()),float(pos.detach().sum()),
                          float(neg.detach().sum()),int((hinge.detach()>0).sum()))
    all_loss=vqa+setting['grounding']*ground+setting['ranking']*rank
    return all_loss,vqa,ground,rank,summaries,len(expanded)

def rank06g_train(vlm,joint,train,validation,plan_by_family,arm,setting,folder,protocol,progress):
    folder=Path(folder)
    learner,name=(vlm,'M1') if joint is None else (joint,'M2')
    named=learner.trainable(name)
    signature=digest([protocol,arm,setting])
    final,last=folder/'best.pt',folder/'last.pt'
    if final.is_file():
        best=torch.load(final,map_location='cpu',weights_only=True)
        if best['signature']!=signature:
            raise ValueError('Completed 06G adapter has different settings')
        learner.restore(name,best['weights'])
        rank06g_logs(folder,best)
        return sha_file(final)
    optimizer=torch.optim.AdamW(named.values(),lr=setting['lr'],weight_decay=.01)
    epoch,offset=0,0
    history,steps,probe=[],[],None
    best=None
    if last.is_file():
        prior=torch.load(last,map_location='cpu',weights_only=True)
        if prior['signature']!=signature:
            raise ValueError('Resume settings differ from saved 06G checkpoint')
        learner.restore(name,prior['weights'])
        optimizer.load_state_dict(prior['optimizer'])
        epoch,offset=prior['epoch'],prior['offset']
        history,steps,probe,best=(prior[k] for k in ('history','steps','probe','best'))

    def checkpoint(ep,position):
        align06b_save(last,dict(signature=signature,weights=align06b_state(learner,name),
            optimizer=optimizer.state_dict(),epoch=ep,offset=position,history=history,steps=steps,probe=probe,best=best))
    plan={family:plan_by_family[family] for family in RANK06G_FAMILIES[arm]}
    validate=align06b_batches(validation,setting['microbatch'])
    is_cuda=vlm.device.type=='cuda'
    for ep in range(epoch,setting['epochs']):
        vlm.model.train()
        batches=align06b_batches(train,setting['microbatch'],setting['seed']+ep)
        groups=[batches[i:i+setting['accumulation']] for i in range(0,len(batches),setting['accumulation'])]
        start_at=offset if ep==epoch else 0
        for i in progress(range(start_at,len(groups)),desc=f'{arm} · epoch {ep+1}'):
            torch.manual_seed(setting['seed']+ep*100000+i)
            optimizer.zero_grad(set_to_none=True)
            micro=groups[i]
            qa_ids=[r['public']['qa_id'] for batch in micro for r in batch]
            counts={name:sum(k in people for k in qa_ids) for name,people in plan.items()}
            counts={k:n for k,n in counts.items() if n}
            stats={k:[0.,0.,0.,0.,0.] for k in counts}
            sums=[0.]*4
            sequences=0
            start=time.perf_counter()
            for rows in micro:
                loss,vqa,ground,rank,summary,n=rank06g_batch(vlm,joint,rows,plan,counts,len(qa_ids),setting)
                if not torch.isfinite(loss):
                    raise ValueError(f'Non-finite objective in {arm}')
                if probe is None and joint is not None and rank.requires_grad and rank.detach().item()>0:
                    probe_names=['fusion.region.1.weight','head.vision.weight',
                                 next(k for k in reversed(named) if k.endswith('.b'))]
                    grads=torch.autograd.grad(rank,[named[k] for k in probe_names],retain_graph=True,allow_unused=True)
                    norms={k:0. if g is None else float(g.float().norm()) for k,g in zip(probe_names,grads,strict=True)}
                    probe=dict(epoch=ep+1,step=i+1,rank_only_grad_norm=norms,
                               nonzero=any(n>0 for n in norms.values()))
                loss.backward()
                sums=[x+float(y.detach()) for x,y in zip(sums,(loss,vqa,ground,rank),strict=True)]
                for family,values in summary.items():
                    stats[family]=[a+b for a,b in zip(stats[family],values,strict=True)]
                sequences+=n
            norm=torch.nn.utils.clip_grad_norm_(named.values(),1.,error_if_nonfinite=True)
            optimizer.step()
            if is_cuda:
                torch.cuda.synchronize(vlm.device)
            elapsed=time.perf_counter()-start
            step=dict(epoch=ep+1,step=i+1,qa=len(qa_ids),qa_sha256=digest(qa_ids),model_forward_calls=len(micro),
                sequences=sequences,loss=sums[0],vqa=sums[1],grounding=sums[2],ranking=sums[3],
                grad_norm=float(norm),wall_seconds=elapsed,gpu_seconds=elapsed if is_cuda else None)
            for family,(count,hinge,pos,neg,violations) in stats.items():
                step.update({f'{family}_count':int(count),f'{family}_rank':hinge/count,
                    f'{family}_positive':pos/count,f'{family}_negative':neg/count,
                    f'{family}_margin_violation_rate':violations/count})
            steps.append(step)
            if (i+1)%setting['checkpoint_steps']==0:
                checkpoint(ep,i+1)
        vlm.model.eval()
        start=time.perf_counter()
        with torch.inference_mode():
            val=sum(float(rank06g_scores(vlm,joint,rows)[0].sum()) for rows in validate)/len(validation)
        if is_cuda:
            torch.cuda.synchronize(vlm.device)
        history.append(dict(epoch=ep+1,validation_answer_ce=val,validation_qa=len(validation),
                validation_forward_calls=len(validate),validation_wall_seconds=time.perf_counter()-start))
        print(f'{arm} · epoch {ep+1} · validation answer CE {val:.4f}',flush=True)
        if not torch.isfinite(torch.tensor(val)):
            raise ValueError('Validation loss is non-finite')
        if best is None or val<best['validation_answer_ce']:
            best=dict(weights=align06b_state(learner,name),validation_answer_ce=val,best_epoch=ep+1)
        checkpoint(ep+1,0)
    if best is None:
        raise ValueError('No validation checkpoint')
    result=dict(best,signature=signature,history=history,steps=steps,probe=probe,
                trainable_parameters=sum(p.numel() for p in named.values()),settings=setting)
    align06b_save(final,result)
    learner.restore(name,result['weights'])
    rank06g_logs(folder,result)
    return sha_file(final)

def rank06g_logs(folder,result):
    steps=result['steps']
    write_csv(folder/'training_steps.csv',steps)
    elapsed=sum(r['wall_seconds'] for r in steps)
    gpu=sum(r['gpu_seconds'] for r in steps) if steps and steps[0]['gpu_seconds'] is not None else None
    rate=result['settings'].get('colab_units_hour')
    summary=dict(optimizer_steps=len(steps),train_qa_exposures=sum(r['qa'] for r in steps),
        training_schedule_sha256=digest([r['qa_sha256'] for r in steps]),
        model_forward_calls=sum(r['model_forward_calls'] for r in steps),sequences=sum(r['sequences'] for r in steps),
        train_wall_seconds=elapsed,gpu_training_wall_seconds=gpu,
        estimated_colab_training_units=gpu*rate/3600 if gpu is not None and rate is not None else None)
    save_json(folder/'training.json',{k:v for k,v in result.items() if k not in ('weights','steps')}|summary)

class Rank06gFusion(Sem06dFusion):
    @torch.inference_mode()
    def generate(self,rows,method,max_tokens,head=None,wrong=None):
        results=super().generate(rows,method,max_tokens,head,wrong)
        if method=='learned':
            for row,out in zip(rows,results,strict=True):
                (_,logw),_=align06c_attention(head,self.vlm,row)
                visual=self.vlm.store.get(row['public']['image_id'])
                out['attention']=logw.exp().reshape(*visual['pre'].shape[:2]).cpu().tolist()
                out['image_content']=visual['content']
        return results

from collections import Counter, defaultdict

from pathlib import Path

import numpy as np

import torch

from PIL import Image, ImageDraw

def rank06g_report(folder,results,pairs,items,repeats):
    for name,records in results.items():
        path=folder/'predictions'/f'{name}.jsonl'
        if not path.with_suffix('.seal.json').exists():
            save_lines(path,records)
    tables=sem06e_report(results,pairs,42,repeats,items)
    for table in tables['metrics']:
        records=[r for r in results[table['arm']] if r['target']!='fracture']
        table['non_fracture_qa']=len(records)
        table['non_fracture_accuracy']=sum(r['correct'] for r in records)/len(records) if records else None
    non_fracture={arm:[r for r in records if r['target']!='fracture'] for arm,records in results.items()}
    non_fracture={arm:records for arm,records in non_fracture.items() if records}
    subset_pairs=[(a,b) for a,b in pairs if a in non_fracture and b in non_fracture]
    if subset_pairs:
        subset_items=[r for r in items if r['gold']['answer_class']!='fracture']
        extra=sem06e_report(non_fracture,subset_pairs,42,repeats,subset_items)
        tables['paired_contrasts'].extend(dict(r,metric='non_fracture_accuracy')
            for r in extra['paired_contrasts'] if r['metric']=='answer_accuracy')
    for name,recs in tables.items():
        write_csv(folder/f'{name}.csv',recs)
    return tables

def rank06g_wrong(source,items):
    plan,labels={},{}
    for r in items:
        q,g=r['public'],r['gold']
        annotation=source.all_annotation(q['image_id'])
        if annotation['annotation_sha256']!=g['annotation_sha256'] or annotation['size']!=g['image_size']:
            raise ValueError('Wrong-region source differs from frozen annotation')
        candidates=[]
        for obj in annotation['clinical_objects']:
            label=obj['class_name']
            box=[v/annotation['size'][i%2] for i,v in enumerate(obj['bbox_native'])]
            if label!=g['answer_class'] and box_iou(box,g['evidence']['bbox'])==0:
                candidates.append((obj['annotation_id'],box,label))
        if candidates:
            other,box,label=min(candidates,key=lambda p:digest([q['qa_id'],p[0]]))
            plan[q['qa_id']]=[(other,box)]
            labels[q['qa_id']]=label
    return plan,labels

def rank06g_swap_summary(pairs,source,donor,folder):
    rows=roles06f_swap_details(pairs,source,donor)
    for r in rows:
        r['grounded_transition']=None if r['both_points_correct'] is None else (
            r['both_answers_correct'] and r['both_points_correct'])
    stats=dict(n=len(rows),unique_donor_images=len({p['swapped']['public']['image_id'] for p in pairs}),
        unique_donor_qa=len({p['donor_qa_id'] for p in pairs}),
        unique_patients=len({p[k]['gold']['patient_id'] for p in pairs for k in ('source','swapped')}),
        donor_reuse=len(rows)-len({p['swapped']['public']['image_id'] for p in pairs}))
    for field,name in [('source_correct','source_accuracy'),('donor_correct','donor_accuracy'),
                       ('answer_changed','answer_change_rate'),('both_answers_correct','correct_transition_rate'),
                       ('grounded_transition','grounded_transition_rate')]:
        values=[r[field] for r in rows if r[field] is not None]
        stats[name]=sum(values)/len(values) if values else None
    write_csv(folder/'per_pair.csv',rows)
    write_csv(folder/'summary.csv',[stats])
    return stats

from collections import Counter, defaultdict

import gc

import json

from pathlib import Path

import tempfile

import numpy as np

from PIL import Image, ImageOps

PROBE07_MODELS = {
    'medgemma': ('google/medgemma-1.5-4b-it', '91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b'),
    'skelex': ('skhoha/SKELEX', '368cae7b05cf649e6dbcddae9a7f00ea4b14bb8e'),
    'imagenet_mae': ('facebook/vit-mae-large', '142cb8c25e1b1bc1769997a919aa1b5a2345a6b8'),
}

def probe07_letterbox(image, canvas):
    resized = ImageOps.contain(image, (canvas, canvas), Image.Resampling.BILINEAR)
    width, height = resized.size
    left, top = (canvas-width)//2, (canvas-height)//2
    square = Image.new('RGB', (canvas, canvas))
    square.paste(resized, (left, top))
    return square, (left/canvas, top/canvas, width/canvas, height/canvas)

def probe07_mae_grid(encoded, side):
    """Undo the MAE patch permutation and return spatial tokens in y,x order."""
    import torch
    tokens = encoded.last_hidden_state[:, 1:]
    restore = encoded.ids_restore
    expected = torch.arange(side*side, device=restore.device).expand(tokens.shape[0], -1)
    if (tokens.shape[:2] != expected.shape or restore.shape != expected.shape
        or encoded.mask.shape != expected.shape or torch.any(encoded.mask != 0)
        or not torch.equal(restore.sort(dim=1).values, expected)):
        raise ValueError('MAE must return every patch and a valid ids_restore permutation')
    tokens = tokens.gather(1, restore.unsqueeze(-1).expand_as(tokens))
    return tokens.reshape(tokens.shape[0], side, side, tokens.shape[-1])

class Probe07Vision:
    def __init__(self, model, processor, *, mae):
        import torch
        self.model = model.requires_grad_(False).eval()
        self.processor = processor
        self.mae = mae
        self.canvas = int(model.config.image_size)
        self.side = self.canvas//int(model.config.patch_size)
        self.width = int(model.config.hidden_size)
        self.device = next(model.parameters()).device
        if {p.dtype for p in model.parameters() if p.is_floating_point()} != {torch.bfloat16}:
            raise ValueError('The frozen encoder must use BF16 weights')
        if mae:
            model.config.mask_ratio = 0.0

    def features(self, images, requests, spatial=False):
        import torch
        prepared, content = zip(*(probe07_letterbox(image, self.canvas) for image in images), strict=True)
        if self.mae:
            options = {'do_resize': False}
        else:
            options = {'do_pan_and_scan': False, 'size': {'height': self.canvas, 'width': self.canvas}}
        pixels = self.processor(images=list(prepared), return_tensors='pt', **options)['pixel_values']
        if tuple(pixels.shape) != (len(images), 3, self.canvas, self.canvas):
            raise ValueError('Unexpected image processor output shape')
        pixels = pixels.to(device=self.device, dtype=torch.bfloat16)
        with torch.inference_mode():
            if self.mae:
                order = torch.arange(self.side**2, device=self.device, dtype=torch.float32)
                output = self.model(pixel_values=pixels, noise=order.expand(len(images), -1))
                grids = probe07_mae_grid(output, self.side)
            else:
                output = self.model(pixel_values=pixels).last_hidden_state
                grids = output.reshape(len(images), self.side, self.side, self.width)
            if grids.dtype != torch.bfloat16 or not torch.isfinite(grids).all():
                raise ValueError('Expected finite BF16 patch features')
            return [(probe06_pool(grid, boxes, area), area,
                     grid.contiguous().view(torch.int16).cpu().numpy() if spatial else None)
                    for grid, boxes, area in zip(grids, requests, content, strict=True)]

    def batched(self, images, requests, batch_size, spatial=False):
        import torch
        results = []
        while len(results) < len(images):
            start = len(results)
            stop = min(start+batch_size, len(images))
            try:
                results.extend(self.features(images[start:stop], requests[start:stop], spatial))
                continue
            except torch.cuda.OutOfMemoryError:
                if stop-start == 1:
                    raise
            batch_size = max(1, (stop-start)//2)
            gc.collect()
            torch.cuda.empty_cache()
            print(f'CUDA memory exhausted; retrying with batch {batch_size}', flush=True)
        return results, batch_size

def probe07_load_medgemma(model_id, revision, token, *, device='cuda'):
    """Read only the vision-tower tensors, with no language model on CPU or GPU."""
    from accelerate import init_empty_weights
    from huggingface_hub import hf_hub_download, list_repo_files
    from safetensors import safe_open
    import torch
    from transformers import AutoConfig, AutoImageProcessor, AutoModel

    reference = dict(repo_id=model_id, revision=revision, token=token)
    names = set(list_repo_files(**reference))
    # Older Gemma 3 exports use the unwrapped prefix; newer exports use model.vision_tower.
    prefixes = ('model.vision_tower.', 'vision_tower.')
    index = 'model.safetensors.index.json'
    keys_by_file = defaultdict(list)
    if index in names:
        weights = json.loads(Path(hf_hub_download(filename=index, **reference)).read_text(encoding='utf-8'))
        for key, filename in weights['weight_map'].items():
            if key.startswith(prefixes):
                keys_by_file[filename].append(key)
    elif 'model.safetensors' in names:
        keys_by_file['model.safetensors'] = None
    if not keys_by_file:
        raise ValueError('No MedGemma vision tower found in the pinned safetensors checkpoint')

    config = AutoConfig.from_pretrained(model_id, revision=revision, token=token).vision_config
    with init_empty_weights():
        vision = AutoModel.from_config(config, attn_implementation='sdpa')
    state = {}
    for filename, keys in sorted(keys_by_file.items()):
        with safe_open(hf_hub_download(filename=filename, **reference), framework='pt', device='cpu') as file:
            for key in keys if keys is not None else file.keys():
                for prefix in prefixes:
                    if key.startswith(prefix):
                        state[key.removeprefix(prefix)] = file.get_tensor(key)
                        break
    vision.load_state_dict(state, strict=True, assign=True)
    vision.to(device=device, dtype=torch.bfloat16)
    processor = AutoImageProcessor.from_pretrained(model_id, revision=revision, token=token)
    return Probe07Vision(vision, processor, mae=False)

def probe07_load_encoder(backend, token=None):
    model_id, revision = PROBE07_MODELS[backend]
    if backend == 'medgemma':
        return probe07_load_medgemma(model_id, revision, token)
    import torch
    from transformers import AutoImageProcessor, ViTMAEModel

    processor = AutoImageProcessor.from_pretrained(model_id, revision=revision, use_fast=False, token=False)
    # Both checkpoints prescribe the same normalization. Pass the same square PIL
    # canvas and verify processor settings before comparing domain pretraining.
    if (not processor.do_normalize or not processor.do_rescale or processor.rescale_factor != 1/255
        or list(processor.image_mean) != [.485, .456, .406]
        or list(processor.image_std) != [.229, .224, .225] or int(processor.resample) != 2):
        raise ValueError(f'Unexpected MAE preprocessing at {model_id}@{revision}')
    model, loading = ViTMAEModel.from_pretrained(model_id, revision=revision, token=False,
        dtype=torch.bfloat16, attn_implementation='sdpa', output_loading_info=True,
        use_safetensors=backend == 'skelex', weights_only=True)
    if (loading['missing_keys'] or loading['mismatched_keys'] or loading['error_msgs']
        or any(not k.startswith('decoder.') for k in loading['unexpected_keys'])):
        raise ValueError(f'Could not load the exact MAE encoder: {loading}')
    if (model.config.image_size, model.config.patch_size, model.config.hidden_size,
        model.config.num_hidden_layers) != (224, 16, 1024, 24):
        raise ValueError(f'Unexpected ViT-Large configuration at {model_id}@{revision}')
    return Probe07Vision(model.to('cuda'), processor, mae=True)

def probe07_atomic_npz(path, arrays):
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.working', delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open('wb') as stream:
            np.savez(stream, **arrays)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)

from collections import Counter, defaultdict

import gc

from pathlib import Path

import numpy as np

PROBE071_PREPROCESSING = {
    'native': {'source': 'GRAZPEDWRI-DX PNG',
               'grayscale_window': 'percentiles on full PNG, clip, scale and round to RGB uint8',
               'window_percentiles': [.05, 99.95],
               'crop': 'exact crop_native xyxy from the fixed ROI manifest, before encoder resize'},
    'medgemma': {
        'resolution': [896, 896], 'patch_grid_hw': [64, 64], 'pan_and_scan': False,
        'resize': 'Pillow bilinear, keep aspect ratio, center on black square',
        'normalization': 'pinned MedGemma image processor',
        'crop_pool': 'area-weighted content mean from frozen vision tower before projector',
        'roi_pool': 'area-weighted overlap with annotation box, excluding padding',
    },
    'vit_mae': {
        'resolution': [224, 224], 'patch_grid_hw': [14, 14], 'mask_ratio': 0,
        'resize': 'Pillow bilinear, keep aspect ratio, center on black square',
        'normalization': {'scale': 1/255, 'mean': [.485, .456, .406], 'std': [.229, .224, .225]},
        'token_order': 'validate all patches and ids_restore permutation, gather y/x order, exclude CLS',
        'crop_pool': 'area-weighted content mean excluding padding',
        'roi_pool': 'area-weighted overlap with annotation box, excluding padding',
    },
    'encoder_dtype': 'bfloat16',
    'pooling_and_storage_dtype': 'float32',
}

from collections import defaultdict

import json

from pathlib import Path

from pickle import UnpicklingError

import tempfile

import time

import numpy as np

import torch

from PIL import Image, ImageDraw

def local07b_sync(vlm):
    if vlm.device.type == 'cuda':
        torch.cuda.synchronize(vlm.device)

def local07b_train(vlm, joint, train, validation, settings, folder, protocol, progress):
    """Equal oracle-only answer-CE budget, resumable at optimizer step granularity."""
    folder = Path(folder)
    final, last = folder/'best.pt', folder/'last.pt'
    adapter = joint.fusion.adapter
    params = list(adapter.parameters())
    signature = digest([protocol, settings])
    optimizer = torch.optim.AdamW(params, lr=settings['lr'], weight_decay=.01)
    if final.is_file():
        result = torch.load(final, map_location='cpu', weights_only=True)
        if result['signature'] != signature:
            raise ValueError('Finished fusion adapter protocol differs')
    else:
        history, steps, best, epoch, start = [], [], None, 0, 0
        if last.is_file():
            prior = torch.load(last, map_location='cpu', weights_only=True)
            if prior['signature'] != signature:
                raise ValueError('Fusion resume protocol differs')
            adapter.load_state_dict(prior['weights'])
            optimizer.load_state_dict(prior['optimizer'])
            history, steps, best, epoch, start = (prior[k] for k in ('history','steps','best','epoch','start'))

        def weights():
            return {key: tensor.detach().cpu().clone() for key, tensor in adapter.state_dict().items()}

        def checkpoint(ep, offset):
            align06b_save(last, dict(signature=signature, weights=weights(), optimizer=optimizer.state_dict(),
                history=history, steps=steps, best=best, epoch=ep, start=offset))

        validation_batches = align06b_batches(validation, settings['microbatch'])
        for ep in range(epoch, settings['epochs']):
            vlm.model.train()
            batches = align06b_batches(train, settings['microbatch'], settings['seed']+ep)
            step_size = settings['accumulation']
            chunks = [batches[i:i+step_size] for i in range(0, len(batches), step_size)]
            for i in progress(range(start if ep == epoch else 0, len(chunks)), desc=f'Oracle epoch {ep+1}'):
                torch.manual_seed(settings['seed']+ep*100000+i)
                batch_group = chunks[i]
                ids = [row['public']['qa_id'] for batch in batch_group for row in batch]
                optimizer.zero_grad(set_to_none=True)
                local07b_sync(vlm)
                t0, objective = time.perf_counter(), 0.
                for batch in batch_group:
                    ce, _ = rank06g_scores(vlm, joint, batch, 'correct')
                    loss = ce.sum()/len(ids)
                    if not torch.isfinite(loss):
                        raise ValueError('Non-finite Oracle answer CE')
                    loss.backward()
                    objective += float(loss.detach())
                norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                optimizer.step()
                local07b_sync(vlm)
                steps.append(dict(epoch=ep+1, step=i+1, qa=len(ids), qa_sha256=digest(ids),
                    ce=objective, grad_norm=float(norm), forward_calls=len(batch_group),
                    gpu_synchronized_wall_seconds=time.perf_counter()-t0))
                if (i+1) % settings['checkpoint_steps'] == 0:
                    checkpoint(ep, i+1)
            vlm.model.eval()
            local07b_sync(vlm)
            t0 = time.perf_counter()
            with torch.inference_mode():
                score = sum(float(rank06g_scores(vlm, joint, batch, 'correct')[0].sum())
                            for batch in validation_batches)/len(validation)
            local07b_sync(vlm)
            if not np.isfinite(score):
                raise ValueError('Non-finite validation answer CE')
            history.append(dict(epoch=ep+1, validation_ce=score, validation_qa=len(validation),
                                gpu_synchronized_wall_seconds=time.perf_counter()-t0))
            if best is None or score < best['validation_ce']:
                best = dict(weights=weights(), validation_ce=score, best_epoch=ep+1)
            checkpoint(ep+1, 0)
            print(f'Oracle epoch {ep+1} · validation answer CE {score:.4f}', flush=True)
        if best is None:
            raise ValueError('Oracle fusion has no validation checkpoint')
        result = dict(best, signature=signature, history=history, steps=steps)
        align06b_save(final, result)
    adapter.load_state_dict(result['weights'])
    vlm.model.eval()
    steps = result['steps']
    budget = dict(trainable_parameters=sum(param.numel() for param in params), optimizer_steps=len(steps),
                  train_qa_exposures=sum(row['qa'] for row in steps),
                  forward_calls=sum(row['forward_calls'] for row in steps),
                  schedule_sha256=digest([row['qa_sha256'] for row in steps]),
                  gpu_synchronized_training_wall_seconds=sum(row['gpu_synchronized_wall_seconds'] for row in steps),
                  gpu_synchronized_validation_wall_seconds=sum(row['gpu_synchronized_wall_seconds']
                                                               for row in result['history']))
    save_json(folder/'training.json', {key:value for key,value in result.items() if key not in ('weights','steps')}
              | {'settings':settings} | budget)
    write_csv(folder/'training_steps.csv', steps)
    return dict(path=str(final), sha256=sha_file(final), **budget)

def local07b_evaluate(vlm, joint, rows, method, tokens, batches, path, protocol, progress,
                      plans=None, grounding=None, wrong=None):
    if not rows:
        return []

    @torch.inference_mode()
    def infer(chunk):
        if joint is None:
            outputs = vlm.generate(chunk, 'M1', tokens)
        else:
            outputs = joint.fusion.generate(chunk, method, tokens, joint.head, wrong)
        ce, scores = rank06g_scores(vlm, joint, chunk, method, wrong)
        if not torch.isfinite(ce).all() or not torch.isfinite(scores).all():
            raise ValueError('Non-finite canonical answer log-probability')
        for row, out, score in zip(chunk, outputs, scores, strict=True):
            uid = row['public']['qa_id']
            out['canonical_logp_mean'] = float(score)
            if plans and method in plans:
                plan = plans[method][uid]
                native = plan['request']['native_xyxy']
                out.update(crop_native_xyxy=native, crop_request_sha256=plan['key'],
                           crop_coverage=local07b_coverage(native, plan['request']['image_size'],
                                                           row['gold']['evidence']['bbox']),
                           crop_applied=joint is not None and getattr(joint.fusion, 'crop_vectors', None) is not None)
            if method == 'learned' and joint is not None:
                attention = grounding[uid]
                if not np.allclose(out['bbox'], attention['bbox'], atol=1e-6, rtol=0):
                    raise ValueError('Predicted crop and learned F2 bbox differ')
                out.update(attention)
        return outputs

    crop_receipt = [plans[method][row['public']['qa_id']]['key'] for row in rows] if plans and method in plans else []
    return align06c_eval(rows, infer, batches, path, [protocol,method,tokens,crop_receipt], progress)

def local07b_probability_pairs(results, comparisons, repeats, seed):
    """Score original answers under identical QA and paired patient draws."""
    stats = []
    for arm, reference in comparisons:
        a = {r['qa_id']:r for r in results[arm]}
        b = {r['qa_id']:r for r in results[reference]}
        ids = sorted(a.keys() & b.keys())
        patients = defaultdict(list)
        valid = []
        for uid in ids:
            left, right = a[uid].get('canonical_logp_mean'), b[uid].get('canonical_logp_mean')
            if left is not None and right is not None:
                patients[a[uid]['patient_id']].append(left-right)
                valid.append(uid)
        if not patients:
            continue
        counts = np.asarray([[sum(patients[p]),len(patients[p])] for p in sorted(patients)])
        n = len(counts)
        sample = np.random.default_rng(seed).multinomial(n, np.full(n, 1/n), size=repeats) @ counts
        lo, hi = np.quantile(sample[:,0]/sample[:,1], [.025,.975])
        stats.append(dict(arm=arm, reference=reference, metric='canonical_logp_mean', matched_qa=len(valid),
            patients=n, delta=float(counts[:,0].sum()/counts[:,1].sum()), ci_lower=float(lo), ci_upper=float(hi),
            raw_exact_agreement=sum(a[key]['raw']==b[key]['raw'] for key in valid)/len(valid)))
    return stats

def local07b_report(folder, results, comparisons, items, repeats, seed):
    tables = rank06g_report(folder, results, comparisons, items, repeats)
    per_class = []
    for arm, rows in results.items():
        for finding in G2_FINDINGS:
            actual = sum(row['target'] == finding for row in rows)
            predicted = sum(row['labels'] == [finding] for row in rows)
            correct = sum(row['target'] == finding and row['correct'] for row in rows)
            per_class.append(dict(arm=arm, finding=finding, support=actual, predicted=predicted, correct=correct,
                recall=correct/actual if actual else None, precision=correct/predicted if predicted else None,
                f1=2*correct/(actual+predicted) if actual+predicted else None))
    tables['per_class'] = per_class
    write_csv(folder/'per_class.csv', per_class)
    write_csv(folder/'probability_contrasts.csv', local07b_probability_pairs(results, comparisons, repeats, seed))
    strata = []
    for arm, rows in results.items():
        available = [r for r in rows if r.get('crop_coverage') is not None]
        for label, subgroup in [
            ('covers_reference', [r for r in available if r['crop_coverage'] >= 1-1e-6]),
            ('partial_or_missed_reference', [r for r in available if r['crop_coverage'] < 1-1e-6]),
            ('point_hit', [r for r in available if r['point_hit'] is True]),
            ('point_miss', [r for r in available if r['point_hit'] is False]),
        ]:
            if subgroup:
                strata.append(dict(arm=arm, stratum=label, qa=len(subgroup),
                    patients=len({r['patient_id'] for r in subgroup}),
                    answer_accuracy=sum(r['correct'] for r in subgroup)/len(subgroup),
                    mean_crop_coverage=sum(r['crop_coverage'] for r in subgroup)/len(subgroup)))
    write_csv(folder/'crop_strata.csv', strata)
    return tables

def local07b_overlays(source, rows, predictions, folder, cache, limit=4):
    folder.mkdir(parents=True, exist_ok=True)
    lookup = {row['qa_id']: row for row in predictions}
    seen = set()
    for row in rows:
        public, gold = row['public'], row['gold']
        stem = public['image_id']
        pred = lookup[public['qa_id']]
        if stem in seen:
            continue
        seen.add(stem)
        raw = source.materialize(stem, gold['image_size'], cache)
        base = render_native(raw['path'])
        base.thumbnail((440, 440), Image.Resampling.LANCZOS)
        heat = np.asarray(pred['attention'], dtype=np.float32)
        raster = Image.fromarray(heat/heat.max())
        x,y,w,h = pred['image_content']
        crop = (x*raster.width, y*raster.height, (x+w)*raster.width, (y+h)*raster.height)
        shade = raster.transform(base.size, Image.Transform.EXTENT, crop, resample=Image.Resampling.BILINEAR)
        base.paste(Image.new('RGB', base.size, '#ff5026'),
                   mask=Image.fromarray(np.clip(np.asarray(shade)*125,0,125).astype(np.uint8)))
        painter = ImageDraw.Draw(base)
        native = [v/gold['image_size'][i%2] for i,v in enumerate(pred['crop_native_xyxy'])]
        for box,color in [(native, '#ffad33'), (pred['bbox'], '#ffffff'), (gold['evidence']['bbox'], '#56daff')]:
            painter.rectangle([v*base.size[i%2] for i,v in enumerate(box)], outline=color, width=2)
        px,py = [v*base.size[i] for i,v in enumerate(pred['point'])]
        painter.ellipse((px-3,py-3,px+3,py+3),fill='#ffffff')
        canvas = Image.new('RGB', (max(base.width,440), base.height+58), '#162536')
        canvas.paste(base, ((canvas.width-base.width)//2,58))
        draw = ImageDraw.Draw(canvas)
        text = (pred['raw'].splitlines() or ['(empty)'])[0][:52].encode('ascii','replace').decode()
        draw.text((8,7), f"Gold: {gold['answer_text']}  Pred: {text}", fill='white')
        draw.text((8,25), 'Blue: annotation   White: predicted box/point   Orange: native crop', fill='white')
        draw.text((8,41), f"Crop coverage: {pred['crop_coverage']:.1%}", fill='white')
        canvas.save(folder/f'{stem}.png')
        if len(seen) == limit:
            break

rank06g_input = contextmanager(rank06g_input)
align06c_ground = torch.inference_mode()(align06c_ground)

"""Frozen G1 local re-encoding, crop cache, and matched F2 residual adapters."""
from contextlib import contextmanager
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

if globals().get('__package__'):
    from .graz_align06b_data import align06b_attention_box, align06b_mass
    from .graz_align06c_alignment import align06c_attention, align06c_features
    from .graz_g2_v2 import digest, render_native, sha_file
    from .graz_semantic06d_model import Sem06dFusion
    from .graz_skelex07a import probe07_atomic_npz


LOCAL07B_VERSION = 'single-view-question-conditioned-local-reencoding-07b'
LOCAL07B_ARMS = {'V1': 'context', 'V2': 'medgemma', 'V3': 'imagenet_mae', 'V4': 'skelex'}
LOCAL07B_QUADRANTS = ((0, 0, .5, .5), (.5, 0, 1, .5), (0, .5, .5, 1), (.5, .5, 1, 1))
LOCAL07B_PADDING = .10


def local07b_native_box(box, size):
    """Expand the detached box by 10% each side and clip in the native pixel frame."""
    x1, y1, x2, y2 = map(float, box)
    w, h = size
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1 and w > 0 and h > 0):
        raise ValueError(f'Invalid normalized crop or native image size: {box}, {size}')
    dx, dy = (x2-x1)*LOCAL07B_PADDING, (y2-y1)*LOCAL07B_PADDING
    return [max(0, math.floor((x1-dx)*w)), max(0, math.floor((y1-dy)*h)),
            min(w, math.ceil((x2+dx)*w)), min(h, math.ceil((y2+dy)*h))]


def local07b_coverage(native, size, gold):
    crop = [v/size[i % 2] for i, v in enumerate(native)]
    overlap = max(0, min(crop[2], gold[2])-max(crop[0], gold[0])) * (
        max(0, min(crop[3], gold[3])-max(crop[1], gold[1])))
    return min(1., overlap/((gold[2]-gold[0])*(gold[3]-gold[1])))


@torch.inference_mode()
def local07b_ground(vlm, head, public_rows):
    """Return G1 geometry using only public question/image fields."""
    results = {}
    for public in public_rows:
        row = {'public': public}
        (_, log_weights), bounds = align06c_attention(head, vlm, row)
        weights = log_weights.exp()
        point, box = align06b_attention_box(weights, bounds)
        visual = vlm.store.get(public['image_id'])
        results[public['qa_id']] = dict(point=point, bbox=box, image_id=public['image_id'],
            attention=weights.reshape(*visual['pre'].shape[:2]).cpu().tolist(), image_content=visual['content'])
    return results


def local07b_plan(rows, method, store, *, grounding=None, wrong=None):
    """Resolve crop requests before evaluation. Predicted plans read no gold bbox."""
    planned = {}
    for row in rows:
        public = row['public']
        uid, image_id = public['qa_id'], public['image_id']
        size = row['gold']['image_size']
        if method == 'learned':
            found = grounding[uid]
            if found['image_id'] != image_id:
                raise ValueError('G1 crop was computed for a different image')
            box = found['bbox']
        elif method == 'correct':
            box = row['gold']['evidence']['bbox']
        elif method == 'wrong':
            box = wrong[uid][0][1]
        elif method == 'mean':
            box = [0, 0, 1, 1]
        else:
            raise ValueError(f'Unknown crop method {method}')
        native = local07b_native_box(box, size)
        request = dict(image_id=image_id, image_size=size, native_xyxy=native,
                       png_sha256=store.get(image_id)['source_sha256'])
        planned[uid] = dict(request=request, key=digest(request), box=box)
    return planned


def local07b_extract_crops(source, requests, encoder, cache, batch):
    images = []
    native = {}
    for row in requests:
        stem = row['image_id']
        if stem not in native:
            file = source.materialize(stem, row['image_size'], cache)
            if file['sha256'] != row['png_sha256']:
                raise ValueError(f'Crop PNG does not match full-image feature cache: {stem}')
            native[stem] = render_native(file['path'])
        images.append(native[stem].crop(row['native_xyxy']))
    vectors, batch = encoder.batched(images, [LOCAL07B_QUADRANTS]*len(images), batch)
    return dict(features=np.stack([value[0] for value in vectors]),
                content_xywh=[value[1] for value in vectors], effective_batch=batch), batch


def local07b_crops(source, plans, loader, folder, native_cache, spec, batch, progress, existing=None):
    """Sharded, sorted PNG/crop-bound cache with one frozen local encoder at a time."""
    requests = {row['key']: row['request'] for plan in plans for row in plan.values()}
    if existing is not None:
        requests = {key: row for key, row in requests.items() if key not in existing}
    keys = sorted(requests, key=lambda key: (requests[key]['image_id'], requests[key]['native_xyxy']))
    values, inventory, encoder = {}, [], None
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for offset in progress(range(0, len(keys), 32), desc=f"{spec['backend']} crop features"):
        chunk = keys[offset:offset+32]
        signature = digest([spec, chunk])
        path = folder/f'{signature}.npz'
        if not path.is_file():
            if encoder is None:
                encoder = loader()
            payload, batch = local07b_extract_crops(source, [requests[key] for key in chunk],
                                                    encoder, native_cache, batch)
            probe07_atomic_npz(path, dict(payload, signature=signature, keys=chunk))
        with np.load(path, allow_pickle=False) as shard:
            data, content = shard['features'], shard['content_xywh']
            if (str(shard['signature']) != signature or shard['keys'].tolist() != chunk
                or data.shape != (len(chunk), 4, spec['width']) or data.dtype != np.float32
                or content.shape != (len(chunk), 4) or not np.isfinite(data).all() or not np.isfinite(content).all()):
                raise ValueError(f'Invalid crop shard {path}')
            values.update(zip(chunk, torch.from_numpy(data), strict=True))
            used_batch = int(shard['effective_batch'])
        inventory.append(dict(file=str(path), sha256=sha_file(path), signature=signature,
                              keys=chunk, effective_batch=used_batch))
    return values, inventory


def local07b_context(vlm, row, method, region):
    features, bounds = align06c_features(vlm, row)
    if method == 'mean':
        area = align06b_mass(bounds)
        value = (area/area.sum()) @ features
        return value.expand(4, -1)
    weights, _ = region
    centers = (bounds[:, :2]+bounds[:, 2:])/2
    center = weights @ centers
    left, top = centers[:, 0] < center[0], centers[:, 1] < center[1]
    split = torch.stack([weights*mask for mask in (left&top, ~left&top, left&~top, ~left&~top)])
    denominator = split.sum(1, keepdim=True)
    return torch.where(denominator > 0, (split @ features)/denominator.clamp_min(1e-12), weights @ features)


class Local07BFusion(nn.Module):
    """Add a capacity-matched residual to the existing four F2 evidence positions."""
    def __init__(self, base, width, plans, crop_vectors):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.vlm = base.vlm
        self.width = width
        self.plans, self.crop_vectors = plans, crop_vectors
        language = self.vlm.embedding.weight.shape[-1]
        self.adapter = nn.Sequential(nn.Linear(width, 128), nn.GELU(), nn.Linear(128, language)).to(self.vlm.device)
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)

    @property
    def model(self):
        return self.vlm.model

    def regional(self, row, method, region):
        if self.crop_vectors is None:
            return local07b_context(self.vlm, row, method, region)
        key = self.plans[method][row['public']['qa_id']]['key']
        value = self.crop_vectors[key].to(self.vlm.device)
        return value.mean(0).expand(4, -1) if method == 'mean' else value

    @contextmanager
    def prepared(self, rows, targets, method, head=None, wrong=None):
        if method == 'none':
            raise ValueError('No-slot generation/scoring must bypass F2')
        with self.base.prepared(rows, targets, method, head, wrong) as packed:
            _, offset, _, regions = packed
            values = torch.stack([self.regional(row, method, region)
                                  for row, region in zip(rows, regions, strict=True)])
            # Fixed padding after per-source normalization keeps every arm's parameter count identical.
            normalized = F.layer_norm(values.float(), (values.shape[-1],))
            if normalized.shape[-1] > self.width:
                raise ValueError('Local encoder wider than the shared adapter input')
            dense = F.pad(normalized, (0, self.width-normalized.shape[-1]))
            residual = self.adapter(dense)*self.base.gate.sigmoid()

            def add_local(_module, _args, embeddings):
                if embeddings.ndim != 3 or embeddings.shape[1] < offset:
                    return embeddings
                result = embeddings.clone()
                result[:, offset-4:offset] += residual.to(embeddings.dtype)
                return result

            handle = self.vlm.embedding.register_forward_hook(add_local)
            try:
                yield packed
            finally:
                handle.remove()

    @torch.inference_mode()
    def generate(self, rows, method, tokens, head, wrong=None):
        return Sem06dFusion.generate(self, rows, method, tokens, head, wrong)


"""Use the original GRAZ ZIP or the verified official Figshare v2 distribution."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import zipfile
import zlib

from PIL import Image

if globals().get('__package__'):
    from .graz_g2_v2 import digest, save_json
    from .graz_template_generator import TemplateArchive


LOCAL07B_FIGSHARE = {
    'dataset.csv': (35026432, 1850724, 'f2e996300443654faa62983b7ef1b4c1'),
    'folder_structure.zip': (34268819, 26304897, 'e484b434286428750e9c838a7ed6ada7'),
    'images_part1.zip': (34268828, 4046496654, '964fae38f2f2b6657463922838ddec0e'),
    'images_part2.zip': (34268849, 4122307169, '4c0e859f24166584bbb34800040d9b71'),
    'images_part3.zip': (34268864, 3851047067, '9c61c1acc2930d414d1e8141e265b01e'),
    'images_part4.zip': (34268891, 4207646096, 'd35abc668fcec0b5805048760fe448de'),
}


def local07b_figshare_ready(directory):
    directory = Path(directory)
    path = directory/'verified_sources.json'
    if not path.is_file() or not (directory/'metadata.zip').is_file():
        return False
    receipt = json.loads(path.read_text(encoding='utf-8'))
    if receipt.get('distribution') != 'figshare-14825193-v2':
        return False
    for name, (file_id, size, md5) in LOCAL07B_FIGSHARE.items():
        path = directory/name
        if (receipt.get('files',{}).get(name) != [file_id,size,md5]
            or not path.is_file() or path.stat().st_size != size):
            return False
    return True


def local07b_prepare_figshare(directory):
    directory = Path(directory)
    if local07b_figshare_ready(directory):
        return
    directory.mkdir(parents=True,exist_ok=True)
    for name,(file_id,size,expected_md5) in LOCAL07B_FIGSHARE.items():
        path = directory/name
        temporary = path.with_suffix(path.suffix+'.partial')
        if not path.is_file():
            print(f'Figshare v2 · {name}',flush=True)
            if not temporary.is_file() or temporary.stat().st_size < size:
                subprocess.run(['curl','--location','--fail','--retry','3','--retry-all-errors',
                                '--continue-at','-','--output',str(temporary),
                                f'https://ndownloader.figshare.com/files/{file_id}'],check=True)
        file = path if path.is_file() else temporary
        checksum = hashlib.md5(usedforsecurity=False)
        with file.open('rb') as stream:
            for chunk in iter(lambda:stream.read(8*1024*1024),b''):
                checksum.update(chunk)
        if file.stat().st_size != size or checksum.hexdigest() != expected_md5:
            raise ValueError(f'Figshare release mismatch for {file}. Choose a clean data directory.')
        if file == temporary:
            temporary.replace(path)
    temporary = directory/'metadata.partial'
    with zipfile.ZipFile(temporary,'w',zipfile.ZIP_STORED) as archive:
        for name in ('dataset.csv','folder_structure.zip'):
            archive.write(directory/name,name)
    temporary.replace(directory/'metadata.zip')
    save_json(directory/'verified_sources.json',
              dict(distribution='figshare-14825193-v2',files=LOCAL07B_FIGSHARE))


class Local07BFigshare(TemplateArchive):
    def __init__(self, directory, cache):
        directory = Path(directory)
        super().__init__(directory/'metadata.zip',cache)
        try:
            for name in LOCAL07B_FIGSHARE:
                if not name.startswith('images_part'):
                    continue
                archive = zipfile.ZipFile(directory/name)
                self.zips.append(archive)
                for member in archive.namelist():
                    image = PurePosixPath(member)
                    if image.suffix.lower() == '.png':
                        self.images[image.stem].append((archive,member))
            self.fingerprint = digest(['figshare-14825193-v2',LOCAL07B_FIGSHARE])
        except Exception:
            self.close()
            raise


def local07b_open_source(archive, directory, cache, manifest):
    if Path(archive).is_file():
        source = TemplateArchive(archive,cache)
        if source.fingerprint != manifest['source']['archive']:
            source.close()
            raise ValueError('Archive differs from the recorded source. Select the prepared Figshare distribution.')
    else:
        if not local07b_figshare_ready(directory):
            raise FileNotFoundError('Missing GRAZ images. Prepare the Figshare image archive.')
        source = Local07BFigshare(directory,cache)
    if source.csv_sha256 != manifest['source']['csv_sha256']:
        source.close()
        raise ValueError('The source dataset.csv checksum differs.')
    return source


class Local07BStagedSource:
    """Native images and annotation records usable after closing the raw archive."""
    def __init__(self, annotations, images):
        self.annotations = annotations
        self.images = images

    def all_annotation(self, stem):
        return self.annotations[stem]

    def materialize(self, stem, size, _destination):
        record = self.images[stem]
        if size != self.annotations[stem]['size'] or not Path(record['path']).is_file():
            raise ValueError(f'Missing local image or incorrect size: {stem}')
        return record


def local07b_stage_native(source, manifest, folder, progress):
    """Stage only cohort PNGs, validate local hits against the source ZIP, and close Drive reads."""
    folder = Path(folder)
    images, annotations = {}, {}
    reused = 0
    for stem in progress(sorted(manifest),desc='Stage train/validation/test PNGs locally',unit='image'):
        item = manifest[stem]
        annotation = source.all_annotation(stem)
        if (annotation['annotation_sha256'],annotation['size']) != (item['annotation_sha256'],item['size']):
            raise ValueError(f'Image or annotation changed after cohort selection: {stem}')
        annotations[stem] = annotation
        entries = source.images[stem]
        if len(entries) != 1:
            raise ValueError(f'Expected one PNG member for {stem}')
        archive, member = entries[0]
        info = archive.getinfo(member)
        file = folder/f'{stem}.png'
        if file.is_file() and file.stat().st_size == info.file_size:
            checksum, crc = hashlib.sha256(), 0
            with file.open('rb') as reader:
                for block in iter(lambda:reader.read(1024*1024),b''):
                    checksum.update(block)
                    crc = zlib.crc32(block,crc)
            if crc == info.CRC:
                with Image.open(file) as image:
                    if list(image.size) != item['size']:
                        raise ValueError(f'Local PNG has incorrect dimensions: {stem}')
                images[stem] = dict(path=str(file),sha256=checksum.hexdigest(),image_member=member,image_crc32=crc)
                reused += 1
                continue
        images[stem] = source.materialize(stem,item['size'],folder)
    return Local07BStagedSource(annotations,images),reused


"""Storage and resume helpers for the standalone 07B notebook."""
import json
from pathlib import Path
import re
import shutil
import tempfile

if globals().get('__package__'):
    from .graz_g2_v2 import sha_file


LOCAL07B_PRE_STORAGE = {
    'source_pipeline_sha256': '31f9dedae5cbb68a3d3df8c2ffc0e8cd3eddd210c441a295e77c4048bd729d4e',
    'orchestration_sha256': '0a887b21e1bdb11b9b26ac595e3bbbfbd2ec9cd83bf64f400bdad892143e944f',
}
LOCAL07B_PRE_STAGING = {
    'source_pipeline_sha256': 'cfb2f14eef84ec39975bedf38602f9c3781ceeaadda9afcd2eb56dd2bcec265a',
    'orchestration_sha256': '1a75ae7539645723d45c6e52ee5bcfd62cc2c26dcceb4ae5761282c2fee001d7',
}


def local07b_storage_protocol(path, current):
    path = Path(path)
    if not path.is_file():
        return current
    previous = json.loads(path.read_text(encoding='utf-8'))
    if previous == current:
        return previous
    if any(previous == (current | version) for version in (LOCAL07B_PRE_STORAGE,LOCAL07B_PRE_STAGING)):
        return previous
    raise ValueError('Checkpoint settings changed. Choose a new run name.')


def local07b_prune_resume(folder, final_sha):
    folder = Path(folder)
    last = folder/'last.pt'
    if last.is_file():
        final = folder/'best.pt'
        if not final.is_file() or sha_file(final) != final_sha:
            raise ValueError(f'Unable to verify the final checkpoint in {folder}')
        last.unlink()


def local07b_stage_file(source, output, checksum):
    """Copy a manifest file atomically only when the local copy needs refreshing."""
    source, output = Path(source), Path(output)
    if not source.is_file():
        raise FileNotFoundError(source)
    if output.is_file() and sha_file(output) == checksum:
        return
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent,suffix='.partial',delete=False) as stream:
        temporary = Path(stream.name)
    try:
        shutil.copyfile(source,temporary)
        if sha_file(temporary) != checksum:
            raise ValueError(f'Dataset checksum failed: {source}')
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def local07b_move_drive_cache(legacy, target, progress):
    legacy = Path(legacy).absolute()
    old, target = legacy.resolve(), Path(target).resolve()
    if old != legacy or old == target or target.is_relative_to(old) or old.is_relative_to(target):
        raise ValueError('Choose separate cache source and destination paths.')
    drive = Path('/content/drive').resolve()
    if target.is_relative_to(drive):
        raise ValueError('Clear FEATURE_CACHE_ROOT when migrating the cache from Drive.')

    files = []
    for path in sorted(old.glob('full_image/*/*.pt')):
        if re.fullmatch(r'[0-9a-f]{20}',path.parent.name) and re.fullmatch(r'[A-Za-z0-9_-]+[.]pt',path.name):
            files.append(path)
    for backend in ('medgemma','imagenet_mae','skelex'):
        for path in sorted((old/'crop'/backend).glob('*.npz')):
            if re.fullmatch(r'[0-9a-f]{64}[.]npz',path.name):
                files.append(path)
    moved = 0
    for old_file in progress(files,desc='Move verified feature cache off Drive'):
        relative = old_file.relative_to(old)
        new_file = target/relative
        if old_file.resolve() != old_file or new_file.resolve() != new_file:
            raise ValueError(f'Cache path contains a shortcut or symbolic link: {relative}')
        if not old_file.is_file():
            continue
        size = old_file.stat().st_size
        checksum = sha_file(old_file)
        if not new_file.is_file():
            new_file.parent.mkdir(parents=True,exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=new_file.parent,suffix='.partial',delete=False) as stream:
                temp = Path(stream.name)
            try:
                shutil.copyfile(old_file,temp)
                if sha_file(temp) != checksum:
                    raise ValueError(f'Cache copy checksum mismatch: {relative}')
                temp.replace(new_file)
            finally:
                temp.unlink(missing_ok=True)
        elif sha_file(new_file) != checksum:
            raise ValueError(f'Destination contains a different checksum: {relative}')
        old_file.unlink()
        moved += size
    return moved


"""Build 07B's own evidence dataset and fit the foundation of the VQA branches."""
from collections import Counter
import json
from pathlib import Path

import torch

if globals().get('__package__'):
    from .graz_align06b_run import align06b_state, align06b_train
    from .graz_align06c_alignment import Align06cAttention, align06c_train_head
    from .graz_align06c_fusion import Align06cFusion, Align06cJoint
    from .graz_g2_v2 import digest, read_lines, save_json, save_lines, sha_file
    from .graz_local07b_storage import local07b_prune_resume, local07b_stage_file
    from .graz_rank06g import Rank06gFusion, rank06g_train
    from .graz_roles06f import roles06f_pairs
    from .graz_semantic06d_model import Sem06dFusion
    from .graz_shared_evidence import shared_evidence_validate, shared_evidence_verify_archive
    from .graz_supervised06e import Sem06eJoint
    from .graz_template_generator import G2_NAMES


LOCAL07B_DATA_VERSION = 'graz-wrist-evidence-07b-v1'
LOCAL07B_DATA_FILES = ('L1.jsonl', 'L2.jsonl', 'patient_splits.json', 'image_swaps.test.jsonl')


def local07b_cohort_digest(levels, splits, swaps):
    # The annotation hash identifies its contents. ZIP wrapper paths can differ for the same release.
    def qa(row):
        return dict(public=row['public'],gold={k:v for k,v in row['gold'].items() if k!='annotation_member'})
    return digest([{level:[qa(row) for row in rows] for level,rows in levels.items()},splits,
                   [dict(pair,source=qa(pair['source']),swapped=qa(pair['swapped'])) for pair in swaps]])


def local07b_labeled_row(source, item):
    public, design = item['public'], item['design']
    ann = source.all_annotation(public['image_id'])
    if public['image_id'] not in source.images or len(source.images[public['image_id']]) != 1:
        raise ValueError(f'Expected one native image for {public["image_id"]}')
    if str(int(public['image_id'].split('_',1)[0])) != design['patient_id']:
        raise ValueError(f'Patient identity differs for {public["qa_id"]}')
    objects = {obj['annotation_id']:obj for obj in ann['clinical_objects']}
    size = ann['size']

    def evidence(handle):
        obj = objects[handle['annotation_id']]
        native = obj['bbox_native']
        return (obj['class_name'], dict(handle, geometry_type=obj['geometry_type'],
            exterior=[[float(value) for value in point] for point in obj['exterior']],
            interior=[[[float(value) for value in point] for point in ring] for ring in obj['interior']],
            bbox_native=native, bbox=[value/size[i%2] for i,value in enumerate(native)]))

    label, target = evidence(item['target'])
    gold = dict(design, qa_id=public['qa_id'], image_id=public['image_id'], split=public['split'],
                answer_class=label, answer_text=G2_NAMES[label], image_size=size,
                annotation_sha256=ann['annotation_sha256'], annotation_member=ann['annotation_member'],
                diagnosis_uncertain=bool((ann['tags'] or {}).get('diagnosis_uncertain',False)),
                review_status='annotation_derived_unreviewed', evidence=target)
    if 'anchor' in item:
        anchor_label, anchor = evidence(item['anchor'])
        gold['anchor_evidence'] = dict(anchor, answer=anchor_label)
    return dict(public=public,gold=gold)


def local07b_prepare_dataset(folder, source, recipe, *, staging=None):
    folder = Path(folder)
    receipt_path = folder/'manifest.json'
    cohort = recipe['expected_cohort']
    identity = dict(archive=source.fingerprint, csv_sha256=source.csv_sha256)
    if receipt_path.is_file():
        manifest = json.loads(receipt_path.read_text(encoding='utf-8'))
        if (manifest.get('version') != LOCAL07B_DATA_VERSION or manifest.get('recipe_sha256') != digest(recipe)
            or manifest.get('cohort_sha256') != cohort or manifest.get('source') != identity
            or set(manifest.get('files',{})) != set(LOCAL07B_DATA_FILES)):
            raise ValueError(f'Foundation dataset source or checksum mismatch in {folder}')
    else:
        levels = {level:[local07b_labeled_row(source,item) for item in recipe['questions'][level]]
                  for level in ('L1','L2')}
        splits = recipe['splits']
        swaps = roles06f_pairs([row for row in levels['L2'] if row['public']['split']=='test'])
        shared_evidence_validate(levels,splits,swaps)
        if local07b_cohort_digest(levels,splits,swaps) != cohort:
            raise ValueError('Encountered a different set of labels, boxes or QA than the locked 07B cohort')
        shared_evidence_verify_archive(source,levels)
        for level,rows in levels.items():
            save_lines(folder/f'{level}.jsonl',rows)
        save_json(folder/'patient_splits.json',splits)
        save_lines(folder/'image_swaps.test.jsonl',swaps)
        manifest = dict(version=LOCAL07B_DATA_VERSION,recipe_sha256=digest(recipe),cohort_sha256=cohort,
                        source=identity,files={name:sha_file(folder/name) for name in LOCAL07B_DATA_FILES},
                        counts={level:dict(Counter(row['public']['split'] for row in rows))
                                for level,rows in levels.items()},image_swaps=len(swaps))
        save_json(receipt_path,manifest)
    active = Path(staging) if staging is not None else folder
    for name,checksum in manifest['files'].items():
        if staging is not None:
            local07b_stage_file(folder/name,active/name,checksum)
        elif not (folder/name).is_file() or sha_file(folder/name) != checksum:
            raise ValueError(f'Dataset checksum failed: {folder/name}')
    if staging is not None:
        local07b_stage_file(receipt_path,active/'manifest.json',sha_file(receipt_path))
    levels = {level:read_lines(active/f'{level}.jsonl') for level in ('L1','L2')}
    splits = json.loads((active/'patient_splits.json').read_text(encoding='utf-8'))
    swaps = read_lines(active/'image_swaps.test.jsonl')
    if local07b_cohort_digest(levels,splits,swaps) != cohort:
        raise ValueError(f'Foundation dataset differs from the recorded cohort at {active}')
    return dict(manifest=manifest,levels=levels,splits=splits,swaps=swaps)


def local07b_fit_foundation(vlm, width, train, validation, stage, seed, microbatch, root, protocol, progress, seed_all):
    """Fit V0 and the Direct Grounding + F2 starting point under 07B's own lineage."""
    root = Path(root)
    l1_train, l1_val = ([row for row in rows if row['public'].get('level','L1')=='L1']
                        for rows in (train,validation))
    epochs = 1 if stage=='smoke' else 2
    settings = dict(lr=2e-4,seed=seed,epochs=epochs,microbatch=microbatch,
                    accumulation=8,checkpoint_steps=64,grounding_weight=.5)
    rank = {key:value for key,value in settings.items() if key!='grounding_weight'}
    rank.update(ranking=.5,grounding=.5,margin=.2,colab_units_hour=None)

    def new_head():
        return Align06cAttention(width,vlm.embedding.weight.shape[-1]).to(vlm.device)

    def fit(name, learner, rows, val, arm, settings, lineage):
        print(f'07B foundation · {name}',flush=True)
        out = root/name
        sha = align06b_train(learner,rows,val,arm,settings,out,[protocol,name,*lineage],progress)
        local07b_prune_resume(out,sha)
        return sha

    def finish(name, joint, lineage):
        directory = root/name
        arm = 'G0' if name=='V0' else 'G1'
        sha = rank06g_train(vlm,joint,train,validation,{},arm,rank,directory,[protocol,name,*lineage],progress)
        state = torch.load(directory/'best.pt',map_location='cpu',weights_only=True)
        local07b_prune_resume(directory,sha)
        return state['weights'],dict(path=str(directory/'best.pt'),sha256=sha,signature=state['signature'])

    for parameter in vlm.trainable('M1').values():
        parameter.requires_grad_(True)
    seed_all(seed)
    m1_sha = fit('M1',vlm,l1_train,l1_val,'M1',settings,[])
    m1 = align06b_state(vlm,'M1')
    seed_all(seed)
    head = new_head()
    head_settings = dict(protocol=[protocol,'alignment'],epochs=1 if stage=='smoke' else 6,seed=seed,
                         margin=.2,contrastive=0.,lr=3e-4,batch=8)
    align06c_train_head(vlm,head,l1_train,l1_val,head_settings,root/'alignment',progress)
    head_sha = sha_file(root/'alignment'/'best.pt')
    local07b_prune_resume(root/'alignment',head_sha)
    for parameter in vlm.trainable('M1').values():
        parameter.requires_grad_(False)
    seed_all(seed)
    fusion = Align06cFusion(vlm,'F2',width)
    f2_sha = fit('F2',fusion,l1_train,l1_val,'M2',dict(settings,grounding_weight=0.),[m1_sha])
    seed_all(seed)
    head.train()
    joint = Align06cJoint(Align06cFusion(vlm,'F2',width),head,{},0.)
    joint.fusion.restore('M2',align06b_state(fusion,'M2'))
    b2_sha = fit('B2',joint,l1_train,l1_val,'M2',dict(settings,epochs=1),[m1_sha,head_sha,f2_sha])
    for parameter in vlm.trainable('M1').values():
        parameter.requires_grad_(True)
    vlm.restore('M1',m1)
    seed_all(seed)
    b3 = Sem06eJoint(Sem06dFusion(vlm,'F2',width),new_head(),{},0.)
    b3.load_state_dict(align06b_state(joint,'M2'))
    del joint, fusion, head
    b3_sha = fit('B3',b3,train,validation,'M2',settings,[m1_sha,b2_sha])
    seed_all(seed)
    direct = Sem06eJoint(Rank06gFusion(vlm,'F2',width),new_head(),{},0.)
    direct.restore('M2',align06b_state(b3,'M2'))
    del b3
    direct_weights, direct_ref = finish('DirectF2',direct,[b3_sha])
    del direct
    vlm.restore('M1',m1)
    seed_all(seed)
    b1_sha = fit('B1',vlm,train,validation,'M1',dict(settings,grounding_weight=0.),[m1_sha])
    seed_all(seed)
    baseline, baseline_ref = finish('V0',None,[b1_sha])
    return dict(V0=baseline, DirectF2=direct_weights),dict(V0=baseline_ref, DirectF2=direct_ref)


"""Crop geometry and separately controllable F2 evidence for Pilot 07B.1."""
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

if globals().get('__package__'):
    from .graz_align06b_data import align06b_cell_bounds, align06b_mass
    from .graz_align06c_fusion import align06c_score
    from .graz_g2_v2 import box_iou, sha_file, write_csv
    from .graz_local07b import Local07BFusion, local07b_coverage, local07b_plan
    from .graz_rank06g import rank06g_scores


ADAPT07B1_VERSION = 'single-view-specialist-evidence-adaptation-07b1'
ADAPT07B1_BACKENDS = {'A1':'context','A2':'medgemma','A3':'imagenet_mae','A4':'skelex'}
ADAPT07B1_RULES = ('R0','R1_10','R1_18','R1_26','R2','R3','R4')
ADAPT07B1_PAIRS = [('A1','A0'),('A2','A1'),('A3','A1'),('A4','A1'),('A4','A3'),('A4','A2')]


def adapt07b1_checkpoint(parent, relative, reference, expected_signature=None):
    path = Path(parent)/relative
    if not path.is_file() or sha_file(path) != reference['sha256']:
        raise ValueError(f'Missing checkpoint or checksum mismatch: {path}')
    state = torch.load(path,weights_only=True,map_location='cpu')
    signature = expected_signature or reference.get('signature')
    if signature and state['signature'] != signature:
        raise ValueError(f'Checkpoint training signature mismatch: {path}')
    return state['weights']


def adapt07b1_box(rule, attention, size):
    if rule == 'R0':
        return attention['bbox']
    if rule.startswith('R1_'):
        w,h = size
        side = min(size)*int(rule.removeprefix('R1_'))/100
        center = [v*d for v,d in zip(attention['point'],size,strict=True)]
        low = [min(max(0.,c-side/2),d-side) for c,d in zip(center,size,strict=True)]
        return [low[0]/w,low[1]/h,(low[0]+side)/w,(low[1]+side)/h]
    if rule not in ('R2','R3'):
        raise ValueError(f'Unknown predicted crop rule {rule}')
    weights = torch.as_tensor(attention['attention'],dtype=torch.float32)
    bounds = align06b_cell_bounds(*weights.shape,attention['image_content'],'cpu')
    flat = weights.flatten()
    order = flat.argsort(descending=True,stable=True)
    cumulative = flat[order].cumsum(0)
    target = (.50 if rule=='R2' else .65)*flat.sum()
    count = min(len(order),int(torch.searchsorted(cumulative,target))+1)
    chosen = bounds[order[:count]]
    return torch.cat((chosen[:,:2].min(0).values,chosen[:,2:].max(0).values)).tolist()


def adapt07b1_plan(rows, rule, store, ground):
    if rule == 'R4':
        return local07b_plan(rows,'correct',store)
    # Geometry sees the frozen attention and native image dimensions.
    mapped = {}
    for row in rows:
        public = row['public']
        uid = public['qa_id']
        location = ground[uid]
        box = adapt07b1_box(rule,location,row['gold']['image_size'])
        mapped[uid] = dict(location,bbox=box)
    return local07b_plan(rows,'learned',store,grounding=mapped)


def adapt07b1_geometry(row, plan, annotation, attention=None):
    gold = row['gold']
    request = plan['request']
    size, pixels = request['image_size'], request['native_xyxy']
    box = [v/size[i%2] for i,v in enumerate(pixels)]
    reference = gold['evidence']['bbox']
    crop_area = (box[2]-box[0])*(box[3]-box[1])
    target_area = (reference[2]-reference[0])*(reference[3]-reference[1])
    coverage = local07b_coverage(pixels,size,reference)
    competitors = set()
    for entry in annotation.get('clinical_objects',[]):
        if entry['class_name'] == gold['answer_class']:
            continue
        other = [v/size[i%2] for i,v in enumerate(entry['bbox_native'])]
        if box_iou(other,box)>0:
            competitors.add(entry['annotation_id'])
    result = dict(crop_native_xyxy=pixels,crop_bbox=box,crop_request_sha256=plan['key'],
        crop_coverage=coverage,crop_iou=box_iou(box,reference),crop_area=crop_area,
        target_to_crop_ratio=coverage*target_area/crop_area,crop_competitors=len(competitors))
    if attention is not None:
        weights = torch.as_tensor(attention['attention'],dtype=torch.float32)
        bounds = align06b_cell_bounds(*weights.shape,attention['image_content'],'cpu')
        mass = align06b_mass(bounds)
        fraction = align06b_mass(bounds,box)/mass.clamp_min(1e-12)
        result['attention_mass_in_crop'] = float(weights.flatten() @ fraction)
    return result


class Adapt07B1Fusion(Local07BFusion):
    @contextmanager
    def use_crop(self, method):
        old = getattr(self,'crop_override',None)
        self.crop_override = method
        try:
            yield
        finally:
            self.crop_override = old

    def regional(self, row, method, region):
        if self.crop_vectors is not None:
            method = getattr(self,'crop_override',None) or method
        return super().regional(row,method,region)


@torch.inference_mode()
def adapt07b1_predictions(vlm, joint, rows, contextual, crop_method, tokens, plans, source, grounding, wrong=None):
    with joint.fusion.use_crop(crop_method):
        values = joint.fusion.generate(rows,contextual,tokens,joint.head,wrong)
        ce, probability = rank06g_scores(vlm,joint,rows,contextual,wrong)
    if not torch.isfinite(ce).all() or not torch.isfinite(probability).all():
        raise ValueError('Non-finite answer likelihood')
    active = crop_method or contextual
    for row, record, logp in zip(rows,values,probability,strict=True):
        uid, stem = row['public']['qa_id'], row['public']['image_id']
        record.update(canonical_logp_mean=float(logp),context_evidence=contextual,crop_evidence=active)
        if active in plans:
            record.update(adapt07b1_geometry(row,plans[active][uid],source.all_annotation(stem),
                                              grounding.get(uid) if active=='learned' else None))
            record['crop_applied'] = joint.fusion.crop_vectors is not None
        if contextual=='learned':
            trace = grounding[uid]
            if not np.allclose(record['bbox'],trace['bbox'],atol=1e-6,rtol=0):
                raise ValueError('Learned contextual box differs from frozen 07B grounding')
            record.update(trace)
    return values,ce


def adapt07b1_geometry_stats(rows):
    keys = ('crop_coverage','crop_iou','crop_area','target_to_crop_ratio','crop_competitors')
    return dict(n_qa=len(rows),n_patients=len({row['patient_id'] for row in rows}),
        answer_accuracy=sum(row['correct'] for row in rows)/len(rows) if rows and 'correct' in rows[0] else None,
        coverage_ge_99=sum(row['crop_coverage']>=.99 for row in rows)/len(rows) if rows else None,
        **{key:float(np.mean([row[key] for row in rows])) if rows else None for key in keys})


def adapt07b1_select(rows, validation):
    if set(rows) != set(ADAPT07B1_RULES):
        raise ValueError('Validation geometry requires all R0–R4 rules')
    if any(row['public']['split']!='validation' for row in validation):
        raise ValueError('Crop selection requires validation QA')
    ids = {row['public']['qa_id'] for row in validation}
    cover = {key:{r['qa_id'] for r in value} for key,value in rows.items()}
    if not ids or any(keys!=ids or len(rows[key])!=len(ids) for key,keys in cover.items()):
        raise ValueError('Geometry rules must be compared on identical validation QA')
    eligible = [rule for rule in ADAPT07B1_RULES if rule!='R4']
    stats = {key:adapt07b1_geometry_stats(value) for key,value in rows.items()}
    best = max(eligible,key=lambda r:(stats[r]['answer_accuracy'],stats[r]['crop_coverage'],stats[r]['crop_iou']))
    return best,stats


def adapt07b1_gain_loss(folder, results, contrasts):
    records = []
    for arm,reference in contrasts:
        left = {row['qa_id']:row for row in results[arm]}
        right = {row['qa_id']:row for row in results[reference]}
        for uid in sorted(left.keys() & right.keys()):
            a,b = left[uid],right[uid]
            records.append(dict(arm=arm,reference=reference,qa_id=uid,patient_id=a['patient_id'],
                gain=bool(a['correct'] and not b['correct']),loss=bool(b['correct'] and not a['correct']),
                candidate_correct=a['correct'],reference_correct=b['correct'],candidate_raw=a['raw'],reference_raw=b['raw']))
    write_csv(Path(folder)/'gain_loss.csv',records)
    sums = defaultdict(Counter)
    for row in records:
        key = row['arm'],row['reference']
        sums[key].update(qa=1,gain=int(row['gain']),loss=int(row['loss']))
    write_csv(Path(folder)/'gain_loss_summary.csv',[dict(arm=a,reference=b,**v) for (a,b),v in sums.items()])


"""Mixed Oracle/Predicted adapter training with validation-only selection."""
from pathlib import Path
import time

import numpy as np
import torch

if globals().get('__package__'):
    from .graz_align06b_run import align06b_batches, align06b_save
    from .graz_align06c_fusion import align06c_score
    from .graz_g2_v2 import digest, save_json, sha_file, write_csv
    from .graz_local07b_run import local07b_sync
    from .graz_local07b_storage import local07b_prune_resume
    from .graz_rank06g import rank06g_scores


def adapt07b1_schedule(rows, seed, epochs):
    if not rows or any(row['public']['split']!='train' for row in rows):
        raise ValueError('Mixed evidence can use only training QA')
    ids = [row['public']['qa_id'] for row in rows]
    if len(ids)!=len(set(ids)):
        raise ValueError('Duplicate train QA')
    oracle_first = set(sorted(ids,key=lambda uid:digest([seed,'mixed_evidence',uid]))[:len(ids)//2])
    schedule = []
    for epoch in range(epochs):
        order = align06b_batches(rows,1,seed+epoch)
        ordered = [row['public']['qa_id'] for batch in order for row in batch]
        oracle = oracle_first if epoch%2==0 else set(ids)-oracle_first
        schedule.append([dict(qa_id=uid,method='correct' if uid in oracle else 'learned') for uid in ordered])
    return schedule


@torch.inference_mode()
def adapt07b1_validate(vlm, joint, rows, tokens, eval_batch):
    if not rows or any(row['public']['split']!='validation' for row in rows):
        raise ValueError('Checkpoint selection requires validation QA')
    results = {}
    for method in ('learned','correct'):
        totals = {'pooled': [0,0,0.], 'L1':[0,0,0.], 'L2':[0,0,0.]}
        pending = align06b_batches(rows,eval_batch)
        while pending:
            batch = pending.pop(0)
            try:
                pred = joint.fusion.generate(batch,method,tokens,joint.head)
                losses, _ = rank06g_scores(vlm,joint,batch,method)
            except torch.cuda.OutOfMemoryError:
                if len(batch)==1:
                    raise
                pivot=(len(batch)+1)//2
                pending[0:0]=[batch[:pivot],batch[pivot:]]
                torch.cuda.empty_cache()
                continue
            if not torch.isfinite(losses).all():
                raise ValueError('Non-finite validation CE')
            for row, value, ce in zip(batch,pred,losses,strict=True):
                correct = int(align06c_score(row,value)['correct'])
                for level in ('pooled',row['public'].get('level','L1')):
                    counts = totals[level]
                    counts[0] += 1
                    counts[1] += correct
                    counts[2] += float(ce)
        results[method] = {key:dict(qa=n,accuracy=hits/n,ce=ce/n)
                           for key,(n,hits,ce) in totals.items() if n}
    return results


def adapt07b1_train(vlm, joint, train, validation, schedule, settings, tokens, eval_batch,
                   folder, protocol, progress):
    folder = Path(folder)
    final,last = folder/'best.pt',folder/'last.pt'
    params = list(joint.fusion.adapter.parameters())
    signature = digest([protocol,settings,schedule,tokens,eval_batch])
    if final.is_file():
        result = torch.load(final,weights_only=True,map_location='cpu')
        if result['signature']!=signature:
            raise ValueError(f'Completed adapter protocol differs at {folder}')
    else:
        optimizer = torch.optim.AdamW(params,lr=settings['lr'],weight_decay=.01)
        epoch,offset,steps,history,best = 0,0,[],[],None
        if last.is_file():
            state = torch.load(last,weights_only=True,map_location='cpu')
            if state['signature']!=signature:
                raise ValueError(f'Adapter resume protocol differs at {folder}')
            joint.fusion.adapter.load_state_dict(state['weights'])
            optimizer.load_state_dict(state['optimizer'])
            epoch,offset,steps,history,best = (state[k] for k in ('epoch','offset','steps','history','best'))
        items = {row['public']['qa_id']:row for row in train}

        def weights():
            return {k:v.detach().cpu().clone() for k,v in joint.fusion.adapter.state_dict().items()}

        def checkpoint(ep,pos):
            align06b_save(last,dict(signature=signature,weights=weights(),optimizer=optimizer.state_dict(),
                epoch=ep,offset=pos,steps=steps,history=history,best=best))

        micro = settings['microbatch']
        step = micro*settings['accumulation']
        for ep in range(epoch,len(schedule)):
            vlm.model.train()
            plan = schedule[ep]
            chunks = [plan[i:i+step] for i in range(0,len(plan),step)]
            for i in progress(range(offset if ep==epoch else 0,len(chunks)),desc=f'Mixed epoch {ep+1}'):
                torch.manual_seed(settings['seed']+100000*ep+i)
                entries = chunks[i]
                optimizer.zero_grad(set_to_none=True)
                local07b_sync(vlm)
                started = time.perf_counter()
                total,calls = 0.,0
                for start in range(0,len(entries),micro):
                    part = entries[start:start+micro]
                    for method in ('correct','learned'):
                        batch = [items[r['qa_id']] for r in part if r['method']==method]
                        if not batch:
                            continue
                        ce,_ = rank06g_scores(vlm,joint,batch,method)
                        loss = ce.sum()/len(entries)
                        if not torch.isfinite(loss):
                            raise ValueError('Non-finite mixed answer CE')
                        loss.backward()
                        total += float(loss.detach())
                        calls += 1
                norm = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                optimizer.step()
                local07b_sync(vlm)
                oracle = sum(r['method']=='correct' for r in entries)
                steps.append(dict(epoch=ep+1,step=i+1,qa=len(entries),oracle=oracle,predicted=len(entries)-oracle,
                                  schedule_sha256=digest(entries),ce=total,grad_norm=float(norm),forward_calls=calls,
                                  gpu_synchronized_wall_seconds=time.perf_counter()-started))
                if (i+1)%settings['checkpoint_steps']==0:
                    checkpoint(ep,i+1)
            vlm.model.eval()
            local07b_sync(vlm)
            started = time.perf_counter()
            validation_metrics = adapt07b1_validate(vlm,joint,validation,tokens,eval_batch)
            local07b_sync(vlm)
            heldout = validation_metrics['learned']['pooled']
            val_score = [heldout['accuracy'],-heldout['ce']]
            history.append(dict(epoch=ep+1,validation=validation_metrics,
                                gpu_synchronized_wall_seconds=time.perf_counter()-started))
            if best is None or val_score>best['validation_score']:
                best = dict(weights=weights(),validation_score=val_score,best_epoch=ep+1)
            checkpoint(ep+1,0)
            print(f'Mixed epoch {ep+1} · Predicted validation accuracy {heldout["accuracy"]:.2%}',flush=True)
        if best is None:
            raise ValueError('No validation checkpoint')
        result = dict(best,signature=signature,steps=steps,history=history)
        align06b_save(final,result)
    joint.fusion.adapter.load_state_dict(result['weights'])
    vlm.model.eval()
    sha = sha_file(final)
    steps = result['steps']
    stats = dict(sha256=sha,path=str(final),signature=signature,trainable_parameters=sum(p.numel() for p in params),
                 exposures=sum(row['qa'] for row in steps),oracle_exposures=sum(row['oracle'] for row in steps),
                 predicted_exposures=sum(row['predicted'] for row in steps),optimizer_steps=len(steps),
                 forward_calls=sum(row['forward_calls'] for row in steps),schedule_sha256=digest(schedule),
                 gpu_synchronized_training_wall_seconds=float(np.sum([s['gpu_synchronized_wall_seconds'] for s in steps])))
    save_json(folder/'training.json',stats | {k:v for k,v in result.items() if k not in ('weights','steps')})
    write_csv(folder/'training_steps.csv',steps)
    local07b_prune_resume(folder,sha)
    return stats


from collections import Counter, defaultdict

from pathlib import Path

import numpy as np

import torch

from PIL import Image, ImageDraw

def rank06g_overlay(source,items,predictions,folder,cache,max_images=5):
    by_id={r['qa_id']:r for r in predictions}
    seen=set()
    for item in items:
        q,g=item['public'],item['gold']
        stem=q['image_id']
        r=by_id.get(q['qa_id'])
        if stem in seen or not r or 'attention' not in r:
            continue
        seen.add(stem)
        original=source.materialize(stem,g['image_size'],cache)
        base=render_native(original['path'])
        base.thumbnail((460,460),Image.Resampling.LANCZOS)
        weights=np.asarray(r['attention'],dtype=np.float32)
        w=Image.fromarray(weights/weights.max())
        left,top,ww,hh=r['image_content']
        sample=w.transform(base.size,Image.Transform.EXTENT,(left*w.width,top*w.height,(left+ww)*w.width,(top+hh)*w.height),
                           resample=Image.Resampling.BILINEAR)
        color=Image.new('RGB',base.size,'#ff5529')
        alpha=Image.fromarray(np.clip(np.asarray(sample)*148,0,148).astype(np.uint8))
        base.paste(color,mask=alpha)
        draw=ImageDraw.Draw(base)
        for box,c in [(g['evidence']['bbox'],'#4deaff'),(r['bbox'],'#ffe558')]:
            if box:
                draw.rectangle([v*base.size[i%2] for i,v in enumerate(box)],outline=c,width=2)
        canvas=Image.new('RGB',(max(460,base.width),base.height+52),'#17242d')
        canvas.paste(base,((canvas.width-base.width)//2,52))
        raw=(r['raw'].splitlines() or ['(empty)'])[0][:53].encode('ascii','replace').decode()
        label=f'Gold: {g["answer_text"]}   Pred: {raw}'
        layer=ImageDraw.Draw(canvas)
        layer.text((8,6),stem,fill='white')
        layer.text((8,27),label,fill='white')
        folder.mkdir(parents=True,exist_ok=True)
        canvas.save(folder/f'{stem}.png')
        if len(seen)==max_images:
            break

"""Domain-enhanced grounding on the locked 07B.1 cohort."""

from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

if globals().get('__package__'):
    from .graz_align06b_data import align06b_attention_box, align06b_cell_bounds, align06b_grid_box, align06b_mass
    from .graz_align06c_alignment import Align06cAttention, align06c_weights
    from .graz_g2_v2 import box_iou


DOMAIN07C_ARMS = {
    'G0': (), 'G1': ('medgemma',), 'G2': ('skelex',), 'G3': ('imagenet_mae',),
    'G4': ('medgemma', 'skelex'), 'G5': ('medgemma', 'imagenet_mae'),
}
DOMAIN07C_PROTOCOLS = ('common14', 'medgemma_grid')
DOMAIN07C_CONTRASTS = (('G4', 'G1'), ('G4', 'G5'), ('G2', 'G3'), ('G1', 'G0'))
DOMAIN07C_CHANNELS = 1024


def domain07c_overlap(source, target):
    """Build separable y/x overlaps in the original image coordinate system."""
    shw, swindow = source
    thw, twindow = target

    def edges(count, start, extent):
        if count < 1 or not (0 <= start < start + extent <= 1 + 1e-8):
            raise ValueError('Invalid letterbox extent')
        return ((torch.linspace(0, 1, count + 1) - start) / extent).clamp(0, 1)

    axes = []
    for axis, sn, tn in zip((1, 0), shw, thw, strict=True):
        s = edges(sn, swindow[axis], swindow[axis + 2])
        t = edges(tn, twindow[axis], twindow[axis + 2])
        overlap = (torch.minimum(t[1:, None], s[None, 1:]) - torch.maximum(t[:-1, None], s[None, :-1])).clamp_min(0)
        if not torch.allclose(overlap.sum(1), t.diff(), atol=1e-6, rtol=0):
            raise ValueError('Source patches do not cover the destination image')
        axes.append(overlap)
    return axes


def domain07c_resample(grid, content, target):
    """Area-average patch vectors. No evidence is allocated to padding-only cells."""
    if (tuple(grid.shape[:2]), tuple(content)) == target:
        return grid
    y, x = domain07c_overlap((grid.shape[:2], content), target)
    y = y / y.sum(1, keepdim=True).clamp_min(1e-12)
    x = x / x.sum(1, keepdim=True).clamp_min(1e-12)
    return torch.einsum('ij,jkc,lk->ilc', y, grid.float(), x).to(grid.dtype)


def domain07c_transfer_mass(attention, content, target):
    """Integrate the source attention density on the MedGemma F2 grid."""
    y, x = domain07c_overlap((attention.shape, content), target)
    y = y / y.sum(0, keepdim=True).clamp_min(1e-12)
    x = x / x.sum(0, keepdim=True).clamp_min(1e-12)
    mass = y @ attention @ x.T
    if (not torch.isfinite(mass).all() or (mass < 0).any()
        or not torch.isclose(attention.sum(), attention.new_tensor(1.), atol=1e-5, rtol=0)
        or not torch.isclose(mass.sum(), mass.new_tensor(1.), atol=1e-5, rtol=0)):
        raise ValueError('Attention transfer changed probability mass or put mass in padding')
    return mass.flatten() / mass.sum()


class Domain07cBank:
    """Expose each matched condition through the store interface used by 06C."""

    def __init__(self, stores, med_layout):
        self.stores = stores
        self.med_layout = med_layout
        self.feature = lru_cache(maxsize=96)(self._feature)

    def layout(self, protocol, stem):
        if protocol == 'common14':
            return (14, 14), (0., 0., 1., 1.)
        if protocol == 'medgemma_grid':
            return self.med_layout[stem]
        raise ValueError(f'Unknown grounding grid {protocol}')

    def _feature(self, protocol, backend, stem):
        with torch.inference_mode(False):
            item = self.stores[backend].get(stem)
            grid = domain07c_resample(item['pre'], item['content'], self.layout(protocol, stem))
            # Use the same channel width across all arms without learned parameters.
            if grid.shape[-1] != DOMAIN07C_CHANNELS:
                shape = (*grid.shape[:2], DOMAIN07C_CHANNELS)
                grid = F.adaptive_avg_pool1d(grid.flatten(0, 1).float(), DOMAIN07C_CHANNELS).reshape(shape).to(grid.dtype)
            return grid.contiguous()

    def view(self, protocol, arm):
        sources = DOMAIN07C_ARMS[arm]

        def get(stem):
            hw, content = self.layout(protocol, stem)
            if sources:
                features = tuple(self.feature(protocol, backend, stem) for backend in sources)
                if len(features) == 1:
                    features = features * 2
                grid = torch.cat(features, dim=-1)
            else:
                grid = torch.zeros(*hw, 2 * DOMAIN07C_CHANNELS, dtype=torch.bfloat16)
            return dict(pre=grid, content=content)

        return SimpleNamespace(get=get)


class Domain07cAttention(Align06cAttention):
    def __init__(self, language, hidden=128, channels=DOMAIN07C_CHANNELS):
        super().__init__(hidden, language, hidden)
        self.projections = nn.ModuleList(nn.Linear(channels, hidden) for _ in range(2))

    def forward(self, features, bounds, tokens):
        # Both nonlinear projection branches are active for every visual arm.
        # Single-source arms apply both projections to the same visual grid.
        parts = features.chunk(2, dim=-1)
        fused = sum(F.gelu(layer(F.layer_norm(value, (value.shape[-1],))))
                    for layer, value in zip(self.projections, parts, strict=True))
        return super().forward(fused, bounds, tokens)


@torch.inference_mode()
def domain07c_trace(vlm, head, public, method='learned'):
    weights, bounds = align06c_weights(vlm, head, {'public': public}, method)
    valid_area = align06b_mass(bounds)
    if not torch.isfinite(weights).all() or not torch.isclose(weights.sum(), weights.new_tensor(1.), atol=1e-5, rtol=0):
        raise ValueError('Grounding attention must be finite and normalized')
    if torch.any(weights[valid_area == 0] != 0):
        raise ValueError('Padding received attention')
    point, box = align06b_attention_box(weights, bounds)
    if method == 'grid':
        box = align06b_grid_box(public['question'])
        point = [(box[0]+box[2])/2, (box[1]+box[3])/2]
    visual = vlm.store.get(public['image_id'])
    trace = dict(qa_id=public['qa_id'],image_id=public['image_id'],point=point,bbox=box,
        attention=weights.reshape(*visual['pre'].shape[:2]).cpu().tolist(),image_content=list(visual['content']))
    return trace, weights, bounds, valid_area


@torch.inference_mode()
def domain07c_ground(vlm, head, rows, method, peers):
    output = []
    for item in rows:
        public = item['public']
        trace, weights, bounds, valid_area = domain07c_trace(vlm,head,public,method)
        point, box = trace['point'], trace['bbox']
        gold = item['gold']
        target = gold['evidence']['bbox']

        def mass(region):
            return float(weights @ (align06b_mass(bounds, region) / valid_area.clamp_min(1e-12)))

        target_mass = mass(target)
        uid = public['qa_id']
        competing = [mass(other) for _, other in peers.get(uid, ())]
        rival = max(competing, default=None)
        area = (target[2]-target[0]) * (target[3]-target[1])
        iou = box_iou(box, target)
        output.append(dict(trace, level=public.get('level', 'L1'),
            patient_id=gold['patient_id'], gold_bbox=target, finding=gold['answer_class'], roi_area=area,
            pointing=target[0]<=point[0]<=target[2] and target[1]<=point[1]<=target[3],
            iou=iou, recall_iou50=iou>=.5, target_mass=target_mass, competing_mass=rival,
            target_minus_competing=None if rival is None else target_mass-rival,
            target_beats_competing=None if rival is None else target_mass>rival))
    return output


DOMAIN07C_QA_METRICS = {'pointing_accuracy': 'pointing', 'mean_iou': 'iou', 'recall_iou50': 'recall_iou50',
    'target_attention_mass': 'target_mass', 'competing_attention_mass': 'competing_mass',
    'target_minus_competing': 'target_minus_competing', 'target_beats_competing': 'target_beats_competing'}
DOMAIN07C_GATE_METRICS = ('region_switching', 'mean_iou', 'target_attention_mass')


def domain07c_units(rows):
    """Build QA, same-image pair and image units before patient-cluster resampling."""
    units = {name: {} for name in (*DOMAIN07C_QA_METRICS, 'region_switching', 'attention_tv')}
    groups = defaultdict(list)
    for r in rows:
        uid, patient = r['qa_id'], r['patient_id']
        for metric, field in DOMAIN07C_QA_METRICS.items():
            if r[field] is not None:
                units[metric][uid] = (patient, float(r[field]))
        groups[(r['level'], r['image_id'])].append(r)
    for key, records in groups.items():
        for left, right in combinations(records, 2):
            if left['gold_bbox'] != right['gold_bbox']:
                tv = np.abs(np.asarray(left['attention']) - np.asarray(right['attention'])).sum() / 2
                ids = tuple(sorted((left['qa_id'], right['qa_id'])))
                units['attention_tv'][ids] = (left['patient_id'], float(tv))
        if len({r['finding'] for r in records}) < 2:
            continue
        switched = all(r['pointing'] for r in records) and len({tuple(r['point']) for r in records}) == len(records)
        units['region_switching'][key] = (records[0]['patient_id'], float(switched))
    return units


def domain07c_report(results, repeats, seed):
    units = {arm: domain07c_units(pred) for arm, pred in results.items()}
    summary, strata, contrasts = [], [], []

    def mean(values):
        return float(np.mean(values)) if values else None

    for arm, table in units.items():
        summary.append(dict(arm=arm, qa=len(results[arm]), pairs=len(table['attention_tv']),
            paired_images=len(table['region_switching']), **{name: float(np.mean([v for _, v in vals.values()]))
                if vals else None for name, vals in table.items()}))
        subsets = defaultdict(list)
        for r in results[arm]:
            size = 'lt_1_percent' if r['roi_area'] < .01 else '1_to_lt_5_percent' if r['roi_area'] < .05 else 'ge_5_percent'
            subsets['roi_size', size].append(r)
            subsets['finding', r['finding']].append(r)
        for (dimension, group), subset in sorted(subsets.items()):
            strata.append(dict(arm=arm, dimension=dimension, group=group, qa=len(subset),
                patients=len({r['patient_id'] for r in subset}), **{metric: mean([r[field] for r in subset if r[field] is not None])
                for metric, field in DOMAIN07C_QA_METRICS.items()}))
    for arm, reference in DOMAIN07C_CONTRASTS:
        for name, values in units[arm].items():
            comparison = units[reference][name]
            if set(values) != set(comparison):
                raise ValueError(f'Unmatched units for paired grounding metric {name}')
            if not values:
                continue
            clusters = defaultdict(list)
            for uid, (patient, value) in values.items():
                other, baseline = comparison[uid]
                if patient != other:
                    raise ValueError('Inconsistent patient identity in paired bootstrap')
                clusters[patient].append(value - baseline)
            sums = np.array([sum(clusters[p]) for p in sorted(clusters)])
            counts = np.array([len(clusters[p]) for p in sorted(clusters)])
            draws = np.random.default_rng(seed).integers(len(clusters), size=(repeats, len(clusters)))
            low, high = np.percentile(sums[draws].sum(1) / counts[draws].sum(1), (2.5, 97.5))
            contrasts.append(dict(arm=arm, reference=reference, metric=name, n=len(values), patients=len(clusters),
                delta=float(sums.sum()/counts.sum()), ci_lower=float(low), ci_upper=float(high)))
    return dict(metrics=summary, strata=strata, paired_contrasts=contrasts)


def domain07c_choose(validation):
    """Pre-test exploratory gate. Prioritize switching, then IoU, then target mass."""
    deltas = {}
    for protocol in DOMAIN07C_PROTOCOLS:
        by_metric = {(r['arm'], r['reference'], r['metric']): r for r in validation[protocol]}
        deltas[protocol] = {f'{a}-{b}': {metric: by_metric.get((a, b, metric), {}).get('delta')
            for metric in DOMAIN07C_GATE_METRICS} for a, b in (('G4', 'G1'), ('G4', 'G5'))}

    def rank(values):
        return tuple(0. if value is None or abs(value)<1e-9 else value for value in values.values())

    chosen = max(DOMAIN07C_PROTOCOLS, key=lambda p: rank(deltas[p]['G4-G1']))
    positive = rank(deltas[chosen]['G4-G1']) > (0., 0., 0.)
    return dict(split='validation', protocol=chosen if positive else None, run_transfer=positive,
        metrics=list(DOMAIN07C_GATE_METRICS), rule='lexicographic paired point estimates; common14 breaks protocol ties',
        domain_gain_over_mae=positive and rank(deltas[chosen]['G4-G5']) > (0., 0., 0.), deltas=deltas)


class Domain07cTransferHead(nn.Module):
    """Supply one mapped attention per QA via the original F2 head interface."""

    def __init__(self, public, grounding, store):
        super().__init__()
        self.pending = iter(public)
        self.remaining = len(public)
        self.grounding, self.store = grounding, store

    def forward(self, _features, bounds, _tokens):
        public = next(self.pending)
        trace = self.grounding[public['qa_id']]
        target = self.store.get(public['image_id'])
        hw, window = tuple(target['pre'].shape[:2]), tuple(target['content'])
        if trace['image_id'] != public['image_id'] or not torch.equal(
            bounds, align06b_cell_bounds(*hw, window, bounds.device)):
            raise ValueError('F2 grounding grid or image changed')
        attention = torch.as_tensor(trace['attention'], dtype=torch.float32)
        weights = domain07c_transfer_mass(attention, trace['image_content'], (hw, window)).to(bounds.device)
        if torch.any(weights[align06b_mass(bounds) == 0] != 0):
            raise ValueError('F2 attention reached padding')
        self.remaining -= 1
        return weights, weights.log()


def domain07c_gain_loss(reference, candidates):
    before = {r['qa_id']: r for r in reference}
    output = []
    for arm, records in candidates.items():
        for r in records:
            prev = before[r['qa_id']]
            ground_gain = bool(r['point_hit'] and not prev['point_hit'])
            answer_gain = bool(r['correct'] and not prev['correct'])
            output.append(dict(arm=arm, qa_id=r['qa_id'], image_id=r['image_id'], patient_id=r['patient_id'],
                old_point_hit=prev['point_hit'], point_hit=r['point_hit'], iou_delta=r['iou']-prev['iou'],
                old_answer_correct=prev['correct'], answer_correct=r['correct'],
                grounding_gain_and_answer_gain=ground_gain and answer_gain,
                grounding_gain_without_answer_gain=ground_gain and not answer_gain,
                grounding_wrong_answer_correct=not r['point_hit'] and r['correct'],
                grounding_correct_answer_wrong=r['point_hit'] and not r['correct']))
    return output


"""Verify, stage and extract full-image spatial feature grids."""

import gc
import json
from pathlib import Path

import numpy as np
import torch

if globals().get('__package__'):
    from .graz_align06b_data import align06b_cell_bounds, align06b_mass
    from .graz_align06b_model import Align06bStore
    from .graz_align06b_run import align06b_save
    from .graz_g2_v2 import digest, render_native, save_json, sha_file
    from .graz_local07b_storage import local07b_stage_file


def domain07c_window(size, canvas):
    width, height = size
    if width >= height:
        w, h = canvas, round(height/width*canvas)
    else:
        w, h = round(width/height*canvas), canvas
    return (((canvas-w)//2)/canvas, ((canvas-h)//2)/canvas, w/canvas, h/canvas)


def domain07c_validate_grid(item, record, image_sha, backend, signature):
    med = backend == 'medgemma'
    canvas = 896 if med else 224
    side, width = (32, 1152) if med else (14, 1024)
    original = 64 if med else 14
    grid = item['pre']
    expected = domain07c_window(record['size'], canvas)
    if (item['signature'] != signature or item['source_sha256'] != image_sha
        or item['annotation_sha256'] != record['annotation_sha256']
        or tuple(item['original_grid']) != (original, original)
        or grid.shape != (side, side, width) or grid.dtype != torch.bfloat16 or not torch.isfinite(grid).all()
        or not np.allclose(item['content'], expected, atol=1e-7, rtol=0)):
        raise ValueError('Spatial cache differs in provenance, layout, letterbox or BF16 grid')
    if med:
        post = item['post']
        if (tuple(item['grid_thw']) != (1, 64, 64) or post.ndim != 2 or post.shape[0] != 256
            or post.dtype != torch.bfloat16 or not torch.isfinite(post).all() or item['deep']):
            raise ValueError('MedGemma projected visual tokens differ from the locked F2 pipeline')
    bounds = align06b_cell_bounds(side, side, item['content'], 'cpu')
    area = align06b_mass(bounds)
    if not torch.isclose(area.sum(), area.new_tensor(1.), atol=1e-6, rtol=0):
        raise ValueError('Valid patches do not tile the original image')
    return dict(native_size=record['size'], canvas=canvas, original_grid=[original, original],
        grid=[side, side], content=list(item['content']), valid_patches=int((area > 0).sum()),
        padding_patches=int((area == 0).sum()), image_sha256=image_sha)


def domain07c_import_skelex(reference, folder, images, source, signature, spec):
    if not reference:
        return set()
    prior = reference['protocol']
    keys = ('model', 'revision', 'dtype', 'torch', 'pil', 'transformers', 'gpu')
    if any(spec[key] != prior[key] for key in keys):
        return set()
    restored = set()
    for part in reference['inventory']['shards']:
        path = Path(reference['inventory']['root'])/part['name']
        if not path.is_file():
            continue
        if sha_file(path) != part['sha256']:
            raise ValueError(f'Old SKELEX cache shard checksum differs at {path}')
        with np.load(path, allow_pickle=False) as raw:
            stems = raw['image_id'].tolist()
            bits, window = raw['patch_bf16_bits'], raw['content_xywh']
            if (str(raw['signature']) != part['signature'] or raw['grid_hw'].tolist() != [14,14]
                or bits.shape != (len(stems),14,14,1024) or bits.dtype != np.int16 or window.shape != (len(stems),4)):
                raise ValueError(f'Old SKELEX shard has invalid spatial layout at {path}')
            for i, stem in enumerate(stems):
                dest = folder/f'{stem}.pt'
                if stem not in images or dest.is_file():
                    continue
                record = images[stem]
                actual = source.materialize(stem, record['size'], folder)['sha256']
                if actual != str(raw['source_sha256'][i]):
                    continue
                item = dict(signature=signature, annotation_sha256=record['annotation_sha256'], source_sha256=actual,
                    original_grid=[14,14], content=window[i].tolist(), pre=torch.from_numpy(bits[i]).view(torch.bfloat16))
                domain07c_validate_grid(item, record, actual, 'skelex', signature)
                align06b_save(dest, item)
                restored.add(stem)
    return restored


def domain07c_cache(backend, spec, source, images, local, persistent, candidates, vision, load_mae,
                    batch, progress, prior_skelex=None):
    signature = digest(spec)
    directory = Path(persistent)/backend/signature[:20] if persistent else None
    store = Align06bStore(Path(local)/backend/signature[:20], spec)
    index_path = directory/'inventory.json' if directory else None
    previous = json.loads(index_path.read_text(encoding='utf-8')) if index_path and index_path.is_file() else {}
    if previous and previous['spec'] != spec:
        raise ValueError(f'Feature cache fingerprint changed at {directory}')
    inventory = dict(previous.get('files', {}))
    known = {}
    missing = {}
    origins = {}
    # The local copy is used for all training and evaluation reads.
    for stem, record in progress(sorted(images.items()), desc=f'{backend} feature cache verification', unit='image'):
        dest = store.path/f'{stem}.pt'
        drive_file = directory/dest.name if directory else None
        if dest.is_file():
            if stem in inventory and sha_file(dest) != inventory[stem]['sha256']:
                raise ValueError(f'Local feature checksum changed at {dest}')
            origins[stem] = 'local'
            continue
        if drive_file and drive_file.is_file():
            checksum = inventory.get(stem, {}).get('sha256') or sha_file(drive_file)
            local07b_stage_file(drive_file, dest, checksum)
            origins[stem] = 'persistent'
            continue
        prior = next((Path(folder)/dest.name for folder in candidates if (Path(folder)/dest.name).is_file()), None)
        if prior is not None:
            local07b_stage_file(prior, dest, sha_file(prior))
            origins[stem] = '07b1_compatible'
        else:
            missing[stem] = record

    if backend == 'skelex' and missing:
        restored = domain07c_import_skelex(prior_skelex, store.path, missing, source, signature, spec)
        for stem in restored:
            origins[stem] = '07a_verified_spatial'
            del missing[stem]

    encoder = None
    try:
        groups = list(sorted(images))
        for offset in progress(range(0,len(groups),32), desc=f'{backend} spatial feature grids', unit='group'):
            stems = groups[offset:offset+32]
            todo = {stem: missing[stem] for stem in stems if stem in missing}
            if todo and backend == 'medgemma':
                store.build(source, todo, vision, store.path, batch_size=batch,
                            limit=spec['grid'], progress=lambda iterable, **_: iterable)
            elif todo:
                encoder = encoder or load_mae(backend)
                files = [source.materialize(stem, record['size'], store.path) for stem, record in todo.items()]
                outputs, batch = encoder.batched([render_native(file['path']) for file in files],
                    [[(0.,0.,1.,1.)]]*len(files), batch, spatial=True)
                for (stem, record), file, (_, content, bits) in zip(todo.items(), files, outputs, strict=True):
                    item = dict(signature=signature, annotation_sha256=record['annotation_sha256'],
                        source_sha256=file['sha256'], original_grid=[14,14], content=list(content),
                        pre=torch.from_numpy(bits).view(torch.bfloat16))
                    align06b_save(store.path/f'{stem}.pt', item)
            changed = False
            for stem in stems:
                record = images[stem]
                raw = source.materialize(stem, record['size'], store.path)
                item = store.get(stem)
                audit = domain07c_validate_grid(item, record, raw['sha256'], backend, signature)
                path = store.path/f'{stem}.pt'
                checksum = sha_file(path)
                entry = dict(sha256=checksum, audit=audit)
                if stem in inventory and inventory[stem] != entry:
                    raise ValueError(f'Feature inventory changed for {stem}')
                if directory and not (directory/path.name).is_file():
                    local07b_stage_file(path, directory/path.name, checksum)
                changed |= stem not in inventory
                inventory[stem] = entry
                known[stem] = entry | {'origin': origins.get(stem, 'extracted')}
            if changed and index_path:
                save_json(index_path, dict(spec=spec, files=inventory))
    finally:
        del encoder
        gc.collect()
        torch.cuda.empty_cache()
    store.get.cache_clear()
    return store, dict(spec=spec, directory=str(directory) if directory else None, files=known)
