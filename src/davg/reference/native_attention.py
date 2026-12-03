
def install_07c2_native_attention(pipeline):
    head = pipeline.Domain07cTransferHead
    if getattr(head.forward, 'native_f2_bounds_07c2', False):
        return
    torch = pipeline.torch

    def forward(self, _features, bounds, _tokens):
        public = next(self.pending)
        uid, image = public['qa_id'], public['image_id']
        trace = self.grounding[uid]
        target = self.store.get(image)
        grid, window = tuple(target['pre'].shape[:2]), tuple(target['content'])
        attention = torch.as_tensor(trace['attention'], dtype=torch.float32)
        if (trace['image_id'] != image or tuple(attention.shape) != grid
            or tuple(trace['image_content']) != window
            or not torch.equal(bounds, pipeline.align06b_cell_bounds(*grid, window, bounds.device))):
            raise ValueError(f'{uid}: 07C.2 source and F2 must share the native layout ({image})')

        # Use the very same device-side bounds F2 uses, including the patch
        # edges that round differently on CPU. Keep the original FP32 masses.
        weights = attention.flatten()
        total = weights.sum()
        if not torch.isfinite(weights).all() or (weights < 0).any():
            raise ValueError(f'{uid}: 07C.2 attention contains non-finite or negative weights')
        if not torch.isclose(total, total.new_tensor(1.), atol=1e-5, rtol=0):
            raise ValueError(f'{uid}: 07C.2 attention must sum to 1; got {float(total):.9f}')
        weights = (weights / total).to(bounds.device)
        padding_mass = weights.masked_fill(pipeline.align06b_mass(bounds) > 0, 0).sum()
        if padding_mass != 0:
            raise ValueError(f'{uid}: attention in F2 padding ({float(padding_mass):.9g} of mass, image {image})')
        self.remaining -= 1
        return weights, weights.log()

    forward.native_f2_bounds_07c2 = True
    head.forward = forward

