import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from davg.kernels import load
from davg.qwen_backend import QwenDAVG, validate_visual
from davg.training import fit_fusion


def test_qwen_block_major_raster_order():
    kernel = load()
    packed = torch.arange(16).reshape(16, 1)
    raster = kernel.probe06_qwen_grid(packed, 4, 4, 2)
    assert raster[..., 0].tolist() == [[0, 1, 4, 5], [2, 3, 6, 7], [8, 9, 12, 13], [10, 11, 14, 15]]


class TinyTokenizer:
    bos_token = None
    pad_token_id = 0
    unk_token_id = 3
    special = {"<|im_end|>": 9, "<|image_pad|>": 10, "<|vision_start|>": 11, "<|vision_end|>": 12}

    def convert_tokens_to_ids(self, value):
        return self.special[value]

    def __call__(self, text, **_):
        tokens = re.findall(r"<\|[^|]+\|>|[A-Za-z]+|\d+|[^\w\s]", text)
        return SimpleNamespace(input_ids=[self.special.get(token, 13 + sum(map(ord, token)) % 30) for token in tokens])

    def batch_decode(self, batches, **_):
        return [" ".join(str(int(token)) for token in ids) for ids in batches]


class TinyProcessor:
    image_token = "<|image_pad|>"
    tokenizer = TinyTokenizer()

    def __init__(self, values, grids):
        self.image_processor = lambda **_: {"pixel_values": values, "image_grid_thw": grids}

    def apply_chat_template(self, messages, **_):
        question = messages[0]["content"][1]["text"]
        return f"<|vision_start|><|image_pad|><|vision_end|>{question} Assistant"


def test_official_qwen_contract_cached_visuals_and_fusion(tmp_path, monkeypatch):
    hf = pytest.importorskip("transformers", minversion="4.57.1")
    if hf.__version__ != "4.57.1":
        pytest.skip("This integration test targets the pinned Transformers implementation")
    config = hf.Qwen3VLConfig(
        text_config={"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1,
                     "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 16,
                     "vocab_size": 64, "rope_scaling": {"rope_type": "default", "mrope_section": [4, 2, 2]}},
        vision_config={"depth": 1, "hidden_size": 16, "intermediate_size": 32, "num_heads": 2,
                       "patch_size": 4, "spatial_merge_size": 2, "temporal_patch_size": 2,
                       "out_hidden_size": 32, "num_position_embeddings": 16, "deepstack_visual_indexes": [0]},
        image_token_id=10, video_token_id=14, vision_start_token_id=11, vision_end_token_id=12,
    )
    model = hf.Qwen3VLForConditionalGeneration(config).to(torch.bfloat16).requires_grad_(False).eval()
    grids = torch.tensor([[1, 2, 4], [1, 2, 2]])
    pixels = torch.randn(12, 96, dtype=torch.bfloat16)
    processor = TinyProcessor(pixels, grids)
    kernel = load()
    vision = kernel.Probe06Vision("qwen3_vl_4b", model, processor)
    values = {}
    for name, (pre, post, content, grid, deep) in zip(("a", "b"), vision.spatial([None, None]), strict=True):
        values[name] = {"pre": pre.clone(), "post": post.flatten(0, 1).clone(), "grid_thw": list(grid),
                        "original_grid": list(pre.shape[:2]), "content": list(content),
                        "deep": [layer.clone() for layer in deep], "source_sha256": name}
        validate_visual(values[name], 32, 2, 32, 1)
    layout = {key: (tuple(v["pre"].shape[:2]), tuple(v["content"])) for key, v in values.items()}
    wrapper = QwenDAVG(model, processor, {"medgemma": values}, layout)
    wrapper.set_foundation(None)
    rows = [{"public": {"qa_id": name, "image_id": name, "question": question},
             "gold": {"answer_text": label}} for name, question, label in
            (("a", "Which finding?", "fracture"), ("b", "What finding lies above this region?", "bone anomaly"))]
    head = wrapper.grounding_head().requires_grad_(False).eval()
    shadow = wrapper.shadow("G1")
    traces = {q["public"]["qa_id"]: wrapper.trace(shadow, head, q["public"]) for q in rows}

    vlm = wrapper.vlm
    inputs, visuals, end, labels, _ = vlm.pack(rows, True, "M1", None)
    with torch.no_grad():
        with vlm.inject(visuals, end, None, "M0"):
            cached = model(**inputs, logits_to_keep=1, use_cache=False).logits
        direct = model(**(inputs | {"pixel_values": pixels}), logits_to_keep=1, use_cache=False).logits
        torch.testing.assert_close(cached, direct, rtol=0, atol=0)
        assert labels.ne(-100).sum(1).tolist() == [2, 3]
        assert inputs["input_ids"].eq(10).sum(1).tolist() == [2, 1]
        assert inputs["attention_mask"][0, 0] == 0
        batched = wrapper.answer_loss(rows, traces)
        singles = torch.stack([wrapper.answer_loss([row], traces) for row in rows]).mean()
        torch.testing.assert_close(batched, singles, atol=0.01, rtol=0)

    wrapper.freeze(True)
    loss = wrapper.answer_loss(rows[:1], traces)
    loss.backward()
    assert any(p.grad is not None and torch.count_nonzero(p.grad) > 0 for p in wrapper.parameters.values())
    assert all(p.grad is None for p in wrapper.model.parameters())
    wrapper.freeze(False)
    predictions = wrapper.predict([row["public"] for row in rows], traces, max_tokens=2)
    assert len(predictions) == 2
    assert all(kernel.valid_box(row["bbox"]) for row in predictions)

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from fit_ablation import infer_etra

    edited = infer_etra(wrapper, [row["public"] for row in rows], traces, 2, "drop", 42)
    assert all(len(item["edit"]["retained_indices"]) == 2 for item in edited)
    assert [item["bbox"] for item in edited] == [traces[row["public"]["qa_id"]]["bbox"] for row in rows]

    train_settings = {"seed": 42, "epochs": 1, "microbatch": 1, "effective_batch": 1, "lr": 5e-5}
    finished = fit_fusion(wrapper, rows[:1], rows[1:], traces, tmp_path, train_settings)
    state = torch.load(tmp_path / "last.pt", map_location="cpu", weights_only=True)
    assert state["optimizer"]["state"] and state["epoch"] == 1 and state["step"] == 0
    (tmp_path / "best.pt").unlink()
    resumed = fit_fusion(wrapper, rows[:1], rows[1:], traces, tmp_path, train_settings)
    assert resumed["history"] == finished["history"]
    for name, weights in finished["weights"].items():
        torch.testing.assert_close(resumed["weights"][name], weights, rtol=0, atol=0)
