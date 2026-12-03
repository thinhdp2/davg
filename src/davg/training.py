"""Training procedures, checkpoint selection on validation, deterministic resume."""
from pathlib import Path
from random import Random
import torch
from tqdm.auto import tqdm
from .io import digest, save_json, sha


def fit_fusion(model, train, validation, traces, path, config):
    path=Path(path); path.mkdir(parents=True,exist_ok=True)
    best_file,last_file=path/'best.pt',path/'last.pt'
    signature=digest(config); k=model.k
    if best_file.exists():
        state=torch.load(best_file,map_location='cpu',weights_only=True)
        if state['signature']!=signature: raise ValueError('Fusion checkpoint protocol changed')
        model.restore_fusion(state['weights']); return state
    model.restore_fusion(model.initial); model.freeze(True)
    optimizer=torch.optim.AdamW(model.parameters.values(),lr=config['lr'],weight_decay=.01)
    start_epoch,start_step,total,best,history=0,0,0.,None,[]
    if last_file.exists():
        state=torch.load(last_file,map_location='cpu',weights_only=True)
        if state['signature']!=signature: raise ValueError('Fusion resume protocol changed')
        model.restore_fusion(state['weights']); optimizer.load_state_dict(state['optimizer'])
        start_epoch,start_step,total,best,history=(state[x] for x in ('epoch','step','total','best','history'))
    def save(epoch,step,total):
        k.align06b_save(last_file,dict(signature=signature,weights=model.fusion_state(),optimizer=optimizer.state_dict(),epoch=epoch,step=step,total=total,best=best,history=history))
    model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    try:
        for epoch in range(start_epoch,config['epochs']):
            order=train.copy(); Random(config['seed']+epoch).shuffle(order)
            batches=k.align06b_batches(order,config['effective_batch'])
            model.model.train()
            current=total if epoch==start_epoch else 0.
            for step in tqdm(range(start_step if epoch==start_epoch else 0,len(batches)),desc=f'Fusion epoch {epoch+1}'):
                group=batches[step]; torch.manual_seed(config['seed']+100000*epoch+step); optimizer.zero_grad(set_to_none=True)
                for i in range(0,len(group),config['microbatch']):
                    chunk=group[i:i+config['microbatch']]; loss=model.answer_loss(chunk,traces)
                    (loss*len(chunk)/len(group)).backward(); current+=float(loss.detach())*len(chunk)
                if any(p.grad is None for p in model.parameters.values()) or any(p.grad is not None for p in model.model.parameters()):
                    raise RuntimeError('Unexpected trainable/frozen gradient')
                torch.nn.utils.clip_grad_norm_(model.parameters.values(),1.,error_if_nonfinite=True); optimizer.step()
                if (step+1)%32==0: save(epoch,step+1,current)
            model.model.eval()
            with torch.no_grad():
                val=sum(float(model.answer_loss([r],traces)) for r in tqdm(validation,desc='Validation CE'))/len(validation)
            history.append(dict(epoch=epoch+1,train_ce=current/len(train),validation_ce=val,qa_exposures=len(train),optimizer_steps=len(batches)))
            if best is None or val<best['validation_ce']: best=dict(epoch=epoch+1,validation_ce=val,weights=model.fusion_state())
            save(epoch+1,0,0.); print(history[-1],flush=True)
        result=dict(best,signature=signature,history=history); k.align06b_save(best_file,result)
        save_json(path/'training.json', {key:value for key,value in result.items() if key!='weights'}|{'checkpoint_sha256':sha(best_file)})
        model.restore_fusion(result['weights']); return result
    finally:
        model.model.gradient_checkpointing_disable(); model.freeze(False)
