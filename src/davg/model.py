"""Public model API for the locked G1/G4/G5 + F2 architecture.

G4: domain representation participates only in grounding. Regional F2 and
context residual use MedGemma features. Prediction accepts public inputs only.
"""
from types import SimpleNamespace
import torch
from .kernels import load


class DAVG:
    def __init__(self, model, processor, stores, layout, initial_weights=None, context_weights=None):
        self.k = k = load()
        self.model = model.requires_grad_(False).eval()
        self.stores = stores
        self.med_store = stores['medgemma']
        self.width = self.med_store.get(next(iter(layout)))['pre'].shape[-1]
        self.bank = k.Domain07cBank(stores, layout)
        self.vlm = k.Align06bVLM(model, processor, 'medgemma', self.med_store, 8, self.width)
        self.foundation = None
        if initial_weights is not None:
            self.set_foundation(initial_weights, context_weights)

    def set_foundation(self, weights, context_weights=None):
        k, vlm = self.k,self.vlm
        old_head = k.Align06cAttention(self.width,vlm.embedding.weight.shape[-1]).to(vlm.device)
        self.foundation = k.Sem06eJoint(k.Sem06dFusion(vlm,'F2',self.width),old_head,{},0.)
        self.foundation.restore('M2',weights)
        self.foundation.requires_grad_(False).eval()
        self.fusion = k.Adapt07B1Fusion(self.foundation.fusion,self.width,{},None)
        if context_weights is not None:
            self.fusion.adapter.load_state_dict(context_weights,strict=True)
        self.parameters = dict(self.fusion.base.region[1].named_parameters(prefix='f2_projection'))
        self.parameters.update(self.fusion.adapter.named_parameters(prefix='context_adapter'))
        if sum(p.numel() for p in self.parameters.values())!=3429504:
            raise ValueError('Fusion trainable parameter count differs from 08C')
        self.freeze(False)
        self.initial = self.fusion_state()

    def shadow(self, arm):
        return SimpleNamespace(device=self.vlm.device,embedding=self.vlm.embedding,tokenizer=self.vlm.tokenizer,
            store=self.bank.view('medgemma_grid',arm))

    def grounding_head(self):
        head=self.k.Domain07cAttention(self.vlm.embedding.weight.shape[-1]).to(self.vlm.device)
        if sum(p.numel() for p in head.parameters())!=838529:
            raise ValueError('Grounding parameter count differs from 08C')
        return head

    def freeze(self, train_fusion):
        self.model.requires_grad_(False)
        for p in self.model.parameters(): p.grad = None
        self.fusion.requires_grad_(False)
        self.foundation.head.requires_grad_(False)
        for p in self.parameters.values(): p.requires_grad_(train_fusion)
        self.model.eval()

    def fusion_state(self):
        return {n:p.detach().cpu().clone() for n,p in self.parameters.items()}

    @torch.no_grad()
    def restore_fusion(self,state):
        if set(state)!=set(self.parameters): raise ValueError('Fusion state keys differ')
        for n,p in self.parameters.items(): p.copy_(state[n])

    @torch.inference_mode()
    def trace(self, shadow, head, public):
        return self.k.domain07c_trace(shadow,head,public)[0]

    def transfer(self, rows, traces):
        return self.k.Domain07cTransferHead([r['public'] for r in rows],traces,self.med_store)

    def answer_loss(self, rows, traces):
        transfer=self.transfer(rows,traces)
        loss=self.k.Align06cFusion.answer_loss(self.fusion,rows,'learned',transfer)
        if transfer.remaining or not torch.isfinite(loss): raise RuntimeError('Invalid fusion forward')
        return loss

    @torch.inference_mode()
    def predict(self, public_rows, traces, max_tokens=28):
        self.model.eval()
        rows=[{'public':p} for p in public_rows]
        transfer=self.transfer(rows,traces)
        result=self.fusion.generate(rows,'learned',max_tokens,transfer)
        if transfer.remaining: raise RuntimeError('Unconsumed attention')
        return result
