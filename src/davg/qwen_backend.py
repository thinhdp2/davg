"""Qwen3-VL inputs, frozen feature storage and the DA-VG model adapter."""

from contextlib import contextmanager
from pathlib import Path
from time import monotonic

import PIL
import torch
from tqdm.auto import tqdm

from .io import digest, save_json, sha
from .kernels import REFERENCE_SHA, load
from .model import DAVG


NATIVE = "qwen3_vl_4b"


def load_backbone(config, token):
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    name, revision = config["model"]
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        name, revision=revision, token=token, torch_dtype=torch.bfloat16,
        device_map={"": 0}, attn_implementation="sdpa",
    ).requires_grad_(False).eval()
    processor = AutoProcessor.from_pretrained(name, revision=revision, token=token)
    if model.config.model_type != "qwen3_vl":
        raise ValueError("The pinned backbone must use the Qwen3-VL implementation")
    return model, processor


def validate_visual(record, grid_limit, merge, language_width, deep_layers):
    """Check native patch coordinates and the post-merger language token sequence."""
    t, h, w = record["grid_thw"]
    expected = (h // merge) * (w // merge)
    if (t != 1 or min(h, w) < merge or h % merge or w % merge
            or record["original_grid"] != [h, w]
            or len(record["pre"].shape) != 3
            or min(record["pre"].shape[:2]) < 1 or max(record["pre"].shape[:2]) > grid_limit
            or tuple(record["content"]) != (0, 0, 1, 1)):
        raise ValueError("Qwen patch grid is inconsistent with its native image")
    tensors = [record["post"], *record["deep"]]
    if (len(record["deep"]) != deep_layers
            or any(x.shape != (expected, language_width) or x.dtype != torch.bfloat16 for x in tensors)
            or record["pre"].dtype != torch.bfloat16
            or not all(torch.isfinite(x).all() for x in [record["pre"], *tensors])):
        raise ValueError("Qwen merger or DeepStack embeddings are invalid")


def image_inputs(processor, config, images):
    return processor.image_processor(
        images=images, return_tensors="pt",
        size={"shortest_edge": config["image_min_pixels"], "longest_edge": config["image_max_pixels"]},
    )


def prepare_features(rows, source, local, cache, shared, encoders, model, processor, config):
    """Build Qwen native features separately and import only verified specialist grids."""
    import transformers

    k = load()
    records = k.align06b_image_manifest(rows)
    staged, _ = k.local07b_stage_native(source, records, local / "native", tqdm)
    vision = k.Probe06Vision(NATIVE, model, processor)
    vision.image_processor = lambda *, images, **_: image_inputs(processor, config, images)
    vc = model.config.vision_config
    limit = config["native_grid_limit"]
    name, revision = config["model"]
    spec = dict(backend=NATIVE, model=name, revision=revision, archive=source.fingerprint, limit=limit,
                processor=digest(processor.image_processor.to_dict()), kernel=REFERENCE_SHA,
                implementation=sha(Path(__file__)), torch=str(torch.__version__), pil=PIL.__version__,
                transformers=transformers.__version__, dtype="bfloat16",
                extraction="Final pre-merger raster grid, post-merger tokens and all native DeepStack layers",
                resolution=[config["image_min_pixels"], config["image_max_pixels"]], merge=vision.merge)
    directory = cache / NATIVE / digest(spec)[:20]
    store = k.Align06bStore(directory, spec)
    index = directory / "inventory.json"
    known = read_inventory(index, spec)
    store.build(staged, records, vision, local / "native", config["native_vision_batch"], limit, tqdm)
    layout = {}
    for stem, record in tqdm(records.items(), desc="Verifying Qwen native and DeepStack features"):
        file = directory / f"{stem}.pt"
        item = store.get(stem)
        validate_visual(item, limit, vision.merge, model.config.text_config.hidden_size, len(vc.deepstack_visual_indexes))
        raw = staged.materialize(stem, record["size"], local / "native")
        if item["annotation_sha256"] != record["annotation_sha256"] or item["source_sha256"] != raw["sha256"]:
            raise ValueError(f"Qwen cache image or annotation differs: {stem}")
        entry = {"sha256": sha(file)}
        if stem in known and known[stem] != entry:
            raise ValueError(f"Qwen cache checksum differs: {stem}")
        known[stem] = entry
        layout[stem] = (tuple(item["pre"].shape[:2]), tuple(item["content"]))
    save_json(index, {"spec": spec, "files": known})
    store.get.cache_clear()
    stores = {"medgemma": store}  # Legacy numerical-kernel slot for the native encoder.
    for backend in sorted(encoders):
        name, revision = k.PROBE07_MODELS[backend]
        spec = dict(model=name, revision=revision, archive=source.fingerprint, backend=backend, grid=14,
                    rendering="native 0.05–99.95 percentile RGB", kernel=REFERENCE_SHA, torch=str(torch.__version__),
                    pil=PIL.__version__, preprocessing="native letterbox, BF16, pinned reference 07C",
                    transformers=transformers.__version__)
        sig = digest(spec)[:20]
        prior = shared / backend / sig
        destination = cache / backend / sig
        if prior.is_dir() and prior.resolve() != destination.resolve():
            prior_records = read_inventory(prior / "inventory.json", spec)
            for stem in records.keys() & prior_records.keys():
                old, new = prior / f"{stem}.pt", destination / f"{stem}.pt"
                if not new.exists() and old.is_file():
                    k.local07b_stage_file(old, new, prior_records[stem]["sha256"])
        stores[backend], _ = k.domain07c_cache(
            backend, spec, staged, records, cache, cache, [], vision, k.probe07_load_encoder, 8, tqdm,
        )
    return stores, layout


def read_inventory(path, spec):
    import json

    if not path.is_file():
        return {}
    inventory = json.loads(path.read_text(encoding="utf-8"))
    if inventory["spec"] != spec:
        raise ValueError(f"Feature inventory specification differs: {path}")
    return inventory["files"]


class QwenDAVG(DAVG):
    """Use the original DA-VG modules with Qwen tokenization and visual embeddings."""

    def __init__(self, model, processor, stores, layout, weights=None, context=None):
        self.k = k = load()
        self.model = model.requires_grad_(False).eval()
        self.stores = stores
        self.med_store = stores["medgemma"]
        self.width = self.med_store.get(next(iter(layout)))["pre"].shape[-1]
        self.bank = k.Domain07cBank(stores, layout)
        self.vlm = k.Align06bVLM(model, processor, NATIVE, self.med_store, 8, self.width)
        self.foundation = None
        if weights is not None:
            self.set_foundation(weights, context)

    def set_foundation(self, weights, context_weights=None):
        k, vlm = self.k, self.vlm
        head = k.Align06cAttention(self.width, vlm.embedding.weight.shape[-1]).to(vlm.device)
        self.foundation = k.Sem06eJoint(k.Sem06dFusion(vlm, "F2", self.width), head, {}, 0.0)
        if weights is not None:
            self.foundation.restore("M2", weights)
        self.foundation.requires_grad_(False).eval()
        self.fusion = k.Adapt07B1Fusion(self.foundation.fusion, self.width, {}, None)
        if context_weights is not None:
            self.fusion.adapter.load_state_dict(context_weights, strict=True)
        self.parameters = dict(self.fusion.base.region[1].named_parameters(prefix="f2_projection"))
        self.parameters.update(self.fusion.adapter.named_parameters(prefix="context_adapter"))
        self.freeze(False)
        self.initial = self.fusion_state()

    def grounding_head(self):
        return self.k.Domain07cAttention(self.vlm.embedding.weight.shape[-1]).to(self.vlm.device)


@contextmanager
def keep_foundation_resume(k):
    """Preserve the archived Foundation algorithms and retain their last.pt files."""
    original = k.local07b_prune_resume
    k.local07b_prune_resume = lambda folder, checksum: verify_final(folder, checksum)
    try:
        yield
    finally:
        k.local07b_prune_resume = original


def verify_final(folder, checksum):
    if sha(Path(folder) / "best.pt") != checksum:
        raise ValueError(f"Foundation checksum differs: {folder}")


def fit_foundation(model, train, val, directory, protocol, budget):
    import transformers

    k, vlm = model.k, model.vlm
    seed = budget["seed"]
    mode = "smoke" if protocol["smoke"] else "all"
    model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    try:
        with keep_foundation_resume(k):
            weights, _ = k.local07b_fit_foundation(vlm, model.width, train, val, mode, seed, 1,
                                                  directory / "foundation", protocol, tqdm, transformers.set_seed)
        transformers.set_seed(seed)
        model.set_foundation(weights["DirectF2"])
        model.fusion.adapter.requires_grad_(True)
        from types import SimpleNamespace

        joint = SimpleNamespace(fusion=model.fusion, head=model.foundation.head)
        settings = dict(seed=seed, lr=5e-5, microbatch=1, accumulation=8, checkpoint_steps=32)
        schedule = k.adapt07b1_schedule(train, seed, 1 if protocol["smoke"] else 2)
        k.adapt07b1_train(vlm, joint, train, val, schedule, settings, budget["max_new_tokens"],
                        budget["evaluation_batch"], directory / "A1", protocol, tqdm)
    finally:
        model.model.gradient_checkpointing_disable()


def probe_optimizer(wrapper, rows, traces, fusion, bench):
    """Compare real microbatch paths on fixed training-only optimizer steps."""
    records = []
    parameters = list(wrapper.parameters.values())
    effective = fusion["effective_batch"]
    groups = [rows[i:i + effective] for i in range(0, len(rows), effective)]
    if len(groups) != bench["updates"] + bench["warmup"] or any(len(x) != effective for x in groups):
        raise ValueError("The benchmark needs complete effective batches")
    control = None
    wrapper.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    try:
        for microbatch in bench["microbatches"]:
            wrapper.restore_fusion(wrapper.initial)
            wrapper.freeze(True)
            wrapper.model.train()
            optimizer = torch.optim.AdamW(parameters, lr=fusion["lr"], weight_decay=0.01)
            elapsed, losses, gradients = [], [], []
            torch.cuda.reset_peak_memory_stats()
            try:
                for step, group in enumerate(groups):
                    torch.manual_seed(fusion["seed"] + step)
                    optimizer.zero_grad(set_to_none=True)
                    torch.cuda.synchronize()
                    started = monotonic()
                    total = 0.0
                    for start in range(0, len(group), microbatch):
                        chunk = group[start:start + microbatch]
                        loss = wrapper.answer_loss(chunk, traces) * len(chunk) / len(group)
                        loss.backward()
                        total += float(loss.detach())
                    if any(p.grad is None for p in parameters) or any(
                        p.grad is not None for p in wrapper.model.parameters()
                    ):
                        raise ValueError("Unexpected frozen or trainable gradients")
                    torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
                    optimizer.step()
                    torch.cuda.synchronize()
                    if step >= bench["warmup"]:
                        elapsed.append(monotonic() - started)
                    losses.append(total)
                    gradients.append(torch.cat([p.grad.detach().cpu().flatten() for p in parameters]))
            except torch.cuda.OutOfMemoryError:
                records.append({"microbatch": microbatch, "status": "OOM"})
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                continue
            result = {"microbatch": microbatch, "status": "complete", "qa_per_second": effective * len(elapsed) / sum(elapsed),
                      "step_seconds": sum(elapsed) / len(elapsed), "train_ce": losses,
                      "peak_allocated": torch.cuda.max_memory_allocated(), "peak_reserved": torch.cuda.max_memory_reserved()}
            if control is None:
                if microbatch != fusion["microbatch"]:
                    raise RuntimeError("Required reference microbatch did not complete")
                control = losses, gradients
            delta = max(abs(a - b) for a, b in zip(losses, control[0], strict=True))
            cosine = min(float(torch.nn.functional.cosine_similarity(a, b, dim=0))
                         for a, b in zip(gradients, control[1], strict=True))
            result.update(max_ce_delta=delta, min_gradient_cosine=cosine,
                          parity=delta <= bench["ce_atol"] and cosine >= bench["gradient_cosine_min"])
            records.append(result)
    finally:
        wrapper.model.gradient_checkpointing_disable()
        wrapper.freeze(False)
    return records
