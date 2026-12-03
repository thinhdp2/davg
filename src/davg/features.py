"""Native-image staging and checksum-verified frozen feature cache."""
from pathlib import Path
import gc
import PIL
import torch
from tqdm.auto import tqdm
from .io import save_json
from .kernels import load, REFERENCE_SHA


def prepare(rows, archive, local, persistent, backends, model, processor):
    k=load(); local=Path(local); persistent=Path(persistent)
    images=k.align06b_image_manifest(rows)
    source=k.TemplateArchive(archive,local/'archive')
    try:
        staged,_=k.local07b_stage_native(source,images,local/'native',tqdm)
        fingerprint=source.fingerprint
    finally:
        source.close()
    vision=k.Probe06Vision('medgemma',model,processor)
    stores, inventories={},{}
    for backend in backends:
        name,revision=k.PROBE07_MODELS[backend]
        spec=dict(model=name,revision=revision,archive=fingerprint,backend=backend,grid=32 if backend=='medgemma' else 14,
                  rendering='native 0.05–99.95 percentile RGB',kernel=REFERENCE_SHA,torch=str(torch.__version__),pil=PIL.__version__,
                  preprocessing='native letterbox, BF16, pinned reference 07C',transformers=__import__('transformers').__version__)
        stores[backend],inventories[backend]=k.domain07c_cache(backend,spec,staged,images,local/'features',persistent,[],vision,
             k.probe07_load_encoder,2 if backend=='medgemma' else 8,tqdm)
    layout={stem:(tuple(rec['audit']['grid']),tuple(rec['audit']['content'])) for stem,rec in inventories['medgemma']['files'].items()}
    del staged,vision; gc.collect(); torch.cuda.empty_cache()
    return stores,layout,inventories
