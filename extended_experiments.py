"""Reproducible extensions of the original CICIoT2023 course project.
Run from the project directory; see README.md and Extended_Experiments.ipynb.
All model choices use validation only. The already inspected test split is not
used here. Original data and models are preserved; new runs report FAR instead of Balanced Accuracy.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
import platform
import time
from pathlib import Path
from copy import deepcopy

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from iot_ids import (BASELINE, CLASS_NAMES, BATCH_SIZE, MLP, AttentionMLPClassifier,
                     build_optimizer, compute_metrics, config_key, experiment_grid,
                     combined_config, best_of, make_loader, predict, set_seed)

ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / 'original' / 'results'
SEEDS = (42, 123, 2026)
SPLIT_SEED = 42
GROUPS = ('extended', 'factorial', 'matched', 'seeds', 'architecture', 'gradients')
ARCH_NAMES = {'mlp': 'MLP', 'embed0': 'Embedding + pooling', 'attn1': 'Attention (1)', 'attn2': 'Attention (2)'}


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def config(**changes):
    return {**BASELINE, **changes}


def fixed_selected_config():
    # Freeze the original best MLP; no test data or new search results used.
    df = pd.read_csv(ARCHIVE / 'experiment_results.csv')
    row = df.sort_values(['val_macro_f1', 'val_mcc'], ascending=False).iloc[0]
    return dict(zip(BASELINE, config_key(row)))


def load_data(quick=False, synthetic=False):
    if synthetic:
        rng = np.random.default_rng(SPLIT_SEED)
        labels = np.tile(np.arange(len(CLASS_NAMES)), 48)
        features = rng.normal(size=(len(labels), 39))
        features[:, 0] += labels / 2
        fingerprint = 'synthetic-smoke-only-v1'
    else:
        path = ROOT / 'data/ciciot2023_subset_400k.parquet'
        frame = pd.read_parquet(path)
        if quick:
            frame, _ = train_test_split(frame, train_size=4096, stratify=frame['label'], random_state=SPLIT_SEED)
        cols = [c for c in frame.columns if c not in ('label', 'attack')]
        if len(cols) != 39:
            raise ValueError(f'Expected 39 features; got {len(cols)}')
        features = frame[cols].to_numpy(dtype=np.float64)
        labels = frame['label'].map({c:i for i,c in enumerate(CLASS_NAMES)}).to_numpy(dtype=np.int64)
        fingerprint = sha256(path)
    if not np.isfinite(features).all():
        raise ValueError('Non-finite features in supplied subset')
    # Identical row order, stratification, seed, split fractions and scaling as original notebook.
    x_tv, _, y_tv, _ = train_test_split(features, labels, test_size=.20, stratify=labels, random_state=SPLIT_SEED)
    xt, xv, yt, yv = train_test_split(x_tv, y_tv, test_size=.25, stratify=y_tv, random_state=SPLIT_SEED)
    scaler = StandardScaler()
    xt = scaler.fit_transform(xt).astype(np.float32)
    xv = scaler.transform(xv).astype(np.float32)
    print(f'Train {len(yt):,} | validation {len(yv):,} | held-out test {len(labels)-len(yt)-len(yv):,} (not evaluated)', flush=True)
    return (xt, yt, xv, yv), fingerprint


def make_model(cfg, arch, n_features):
    if arch == 'mlp':
        return MLP(n_features, len(CLASS_NAMES), int(cfg['n_layers']), int(cfg['n_neurons']), float(cfg['dropout']), str(cfg['activation']))
    blocks = {'embed0':0, 'attn1':1, 'attn2':2}[arch]
    return AttentionMLPClassifier(n_features, len(CLASS_NAMES), cfg, n_blocks=blocks)


def training(cfg, arch, data, device, seed, epochs, patience, diagnostics=False):
    """Same training protocol as source; add synchronized timings and diagnostics.
    Update time includes loading/transfers/forward/backward/optimizer and loss
    accounting. Fit time also includes per-epoch evaluations and checkpointing.
    """
    xt, yt, xv, yv = data
    set_seed(seed)
    model = make_model(cfg, arch, xt.shape[1]).to(device)
    if arch != 'mlp':  # original attention training resets RNG after initialization
        set_seed(seed)
    opt = build_optimizer(model, cfg['optimizer'], cfg['lr'])
    criterion = nn.CrossEntropyLoss()
    loader = make_loader(xt, yt, shuffle=True)
    history, gradient_rows, count_rows = [], [], []
    best_state, best_f1, best_epoch, stale = None, -1.0, 0, 0
    linear = [(n,m) for n,m in model.named_modules() if isinstance(m,nn.Linear)]
    sync(device)
    fit_start = time.perf_counter()
    for epoch in range(1, epochs+1):
        model.train()
        train_sum = 0.0
        seen = 0
        grad = {n: [] for n,_ in linear}
        sync(device)
        start = time.perf_counter()
        for step, (xb,yb) in enumerate(loader):
            xb,yb = xb.to(device),yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            if diagnostics and step < 5:
                for n,m in linear:
                    if m.weight.grad is not None:
                        # RMS is comparable across layers of different sizes.
                        grad[n].append(float(m.weight.grad.detach().norm().item()/math.sqrt(m.weight.numel())))
            opt.step()
            train_sum += float(loss.item()) * len(yb)
            seen += len(yb)
        sync(device)
        update_s = time.perf_counter()-start
        model.eval()
        val_sum, val_n = 0.0, 0
        with torch.no_grad():
            for xb,yb in make_loader(xv,yv,shuffle=False):
                xb,yb = xb.to(device),yb.to(device)
                val_sum += float(criterion(model(xb),yb).item()) * len(yb)
                val_n += len(yb)
        tp, vp = predict(model,xt,device), predict(model,xv,device)
        tf, vf = [float(f1_score(y,p,average='macro',labels=list(range(len(CLASS_NAMES))),zero_division=0)) for y,p in [(yt,tp),(yv,vp)]]
        hist = dict(epoch=epoch, train_loss=train_sum/seen, val_loss=val_sum/val_n,
                    train_macro_f1=tf, val_macro_f1=vf, update_seconds=update_s)
        history.append(hist)
        counts = np.bincount(vp,minlength=len(CLASS_NAMES))
        count_rows.extend(dict(epoch=epoch, target=c, predicted_count=int(counts[i]), predicted_fraction=float(counts[i]/len(yv))) for i,c in enumerate(CLASS_NAMES))
        if diagnostics:
            gradient_rows.extend(dict(epoch=epoch, layer=n, grad_rms=float(np.mean(v))) for n,v in grad.items() if v)
        print(f'  epoch {epoch:02d}: CE={hist["train_loss"]:.4f} val CE={hist["val_loss"]:.4f} train F1={tf:.4f} val F1={vf:.4f} update={update_s:.2f}s',flush=True)
        if vf > best_f1 + 1e-4:
            best_f1,best_epoch,stale = vf,epoch,0
            best_state = deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    train_metrics = compute_metrics(yt,predict(model,xt,device))
    val_metrics = compute_metrics(yv,predict(model,xv,device))
    sync(device)
    fit_seconds = time.perf_counter()-fit_start
    return model, dict(history=history, gradients=gradient_rows, prediction_counts=count_rows,
                       best_epoch=best_epoch, epochs_run=len(history),
                       fit_seconds=fit_seconds, update_seconds=sum(h['update_seconds'] for h in history),
                       update_seconds_per_epoch=float(np.mean([h['update_seconds'] for h in history])),
                       n_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                       **{f'train_{k}':v for k,v in train_metrics.items()},
                       **{f'val_{k}':v for k,v in val_metrics.items()})


@torch.inference_mode()
def benchmark(model, xv, device, quick=False):
    """Model-only synchronized wall-clock latency, no H2D, scaling or argmax.
    Fixed validation batches; rotate samples for batch 1. Warm-up excluded.
    The same benchmark protocol is used for every architecture and seed.
    """
    model.eval()
    results = []
    rng = np.random.default_rng(42)
    for requested in (1,1024):
        b = min(requested,len(xv))
        reps = 8 if quick else (200 if b==1 else 60)
        warmup = 3 if quick else 20
        pool = torch.as_tensor(xv[rng.choice(len(xv),size=min(len(xv),max(8,b)),replace=False)],device=device)
        batches = [pool[i:i+1] for i in range(len(pool))] if b==1 else [pool[:b]]
        for i in range(warmup):
            model(batches[i % len(batches)])
        sync(device)
        times = []
        for i in range(reps):
            sync(device)
            t = time.perf_counter()
            model(batches[i % len(batches)])
            sync(device)
            times.append((time.perf_counter()-t)*1000)
        a = np.array(times)
        results.append(dict(batch_size=b, requested_batch_size=requested, repeats=reps, warmup=warmup,
                            latency_p50_ms=float(np.median(a)), latency_p95_ms=float(np.percentile(a,95)),
                            latency_mean_ms=float(a.mean()), throughput_samples_s=float(b*1000/a.mean()),
                            latency_samples_ms=times))
    return results


class Runner:
    def __init__(self, out, quick=False, synthetic=False, device='auto', cpu_threads=2):
        self.out = Path(out).resolve()
        protected = (ROOT / 'results' / 'full', ROOT / 'original', ROOT / 'results' / 'archived_figures')
        if any(self.out == p or p in self.out.parents for p in protected):
            raise ValueError(f'Historical output is read-only for training; use a new directory: {self.out}')
        self.out.mkdir(parents=True,exist_ok=True)
        self.quick = quick or synthetic
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if device=='auto' else torch.device(device)
        if self.device.type=='cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable')
        torch.set_num_threads(cpu_threads)
        self.data, fingerprint = load_data(quick, synthetic)
        self.meta = dict(dataset_sha256=fingerprint, split_seed=SPLIT_SEED, quick=self.quick, synthetic=synthetic,
                         train_size=len(self.data[1]), val_size=len(self.data[3]), batch_size=BATCH_SIZE,
                         device=str(self.device), hardware=torch.cuda.get_device_name(self.device) if self.device.type=='cuda' else platform.processor() or platform.machine(),
                         torch=str(torch.__version__), cuda=torch.version.cuda, numpy=np.__version__, pandas=pd.__version__,
                         sklearn=__import__('sklearn').__version__, cpu_threads=cpu_threads, python=platform.python_version(),
                         source_sha256={p:sha256(ROOT/p) for p in ['extended_experiments.py','iot_ids.py']})
        meta_path=self.out/'metadata.json'
        if meta_path.exists() and json.loads(meta_path.read_text())!=self.meta:
            raise RuntimeError(f'Run metadata changed. Use a new --output folder (do not mix timings): {self.out}')
        atomic_json(meta_path,self.meta)
        self.selected = fixed_selected_config()
        self.index=[]
        self.seeds=(42,123) if self.quick else SEEDS

    def run(self, group, label, cfg, arch='mlp', seed=42, epochs=15, patience=3, diagnostics=False, timing=False):
        epochs = min(epochs,2) if self.quick else epochs
        patience = min(patience,epochs) if self.quick else patience
        spec=dict(config=dict(zip(BASELINE,config_key(cfg))), arch=arch, seed=seed, max_epochs=epochs, patience=patience,
                  diagnostics=diagnostics, timing=timing)
        key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:16]
        path=self.out/'runs'/f'{key}.json'
        if path.exists():
            result=json.loads(path.read_text())
            if result['spec'] != spec: raise RuntimeError('Run ID collision')
            print(f'Cached: {group}/{label} seed={seed}',flush=True)
        else:
            print(f'\n{group}/{label} seed={seed} {spec}',flush=True)
            model,result=training(spec['config'],arch,self.data,self.device,seed,epochs,patience,diagnostics)
            result['spec']=spec
            if timing:
                result['inference']=benchmark(model,self.data[2],self.device,self.quick)
            path.parent.mkdir(parents=True,exist_ok=True)
            # Persist restored model weights and complete logs. JSON is the completion marker.
            ckpt=path.with_suffix('.pt')
            tmp=ckpt.with_suffix('.pt.tmp')
            torch.save({'spec':spec,'state_dict':{k:v.detach().cpu() for k,v in model.state_dict().items()}},tmp)
            tmp.replace(ckpt)
            atomic_json(path,result)
            del model
        # Group membership is persisted independently so shared runs are never retrained.
        member=dict(group=group,label=label,run_id=key,seed=seed)
        index_path=self.out/'members.json'
        old=json.loads(index_path.read_text()) if index_path.exists() else []
        if member not in old:
            atomic_json(index_path,old+[member])
        self.export()
        return result

    def export(self):
        index_path=self.out/'members.json'
        if not index_path.exists(): return
        summary, hist, grads, counts, timings, raw = [],[],[],[],[],[]
        for m in json.loads(index_path.read_text()):
            r=json.loads((self.out/'runs'/f'{m["run_id"]}.json').read_text()); s=r['spec']
            common={**m,**s['config'],'arch':s['arch'],'max_epochs':s['max_epochs'],'patience':s['patience']}
            summary.append({**common,**{k:v for k,v in r.items() if isinstance(v,(int,float,str))}})
            hist.extend({**common,**h} for h in r['history'])
            grads.extend({**common,**h} for h in r['gradients'])
            counts.extend({**common,**h} for h in r['prediction_counts'])
            for t in r.get('inference',[]):
                timings.append({**common,**{k:v for k,v in t.items() if k!='latency_samples_ms'}})
                raw.extend({**common,'batch_size':t['batch_size'],'repeat':i+1,'latency_ms':v} for i,v in enumerate(t['latency_samples_ms']))
        for name,rows in [('summary',summary),('epoch_history',hist),('gradient_history',grads),('prediction_counts',counts),('inference_timing',timings),('inference_raw',raw)]:
            if rows: pd.DataFrame(rows).to_csv(self.out/f'{name}.csv',index=False)

    def group(self, name):
        if name=='ofat':
            records=[]
            for c in experiment_grid():
                r=self.run(name,c['varied'],c)
                records.append({**c,'val_macro_f1':r['val_macro_f1'],'val_mcc':r['val_mcc']})
            chosen=combined_config(records)
            self.run(name,'best of each factor',chosen)
        elif name=='extended':
            for opt,lr in [('adam',1e-4),('adam',1e-3),('sgd',1e-3),('sgd',1e-2)]:
                self.run(name,f'{opt.upper()} {lr:g}',config(optimizer=opt,lr=lr),epochs=50,patience=50)
        elif name=='factorial':
            # Run every cell on the current hardware, rather than mix old/new results.
            for w in (64,128,512):
                for p in (0.,.2,.5):
                    self.run(name,f'H={w}, p={p:g}',config(n_neurons=w,dropout=p))
        elif name=='matched':
            for d,w in [(1,472),(2,128),(3,95)]:
                self.run(name,f'L={d}, H={w}',config(n_layers=d,n_neurons=w))
        elif name=='seeds':
            for seed in self.seeds:
                for act in ('relu','leaky_relu','tanh'):
                    self.run(name,act,config(activation=act),seed=seed)
        elif name=='architecture':
            # Fixed selected MLP head, equal epoch cap/patience, same device/inputs.
            for seed in self.seeds:
                for arch in ARCH_NAMES:
                    self.run(name,ARCH_NAMES[arch],self.selected,arch=arch,seed=seed,timing=True)
        elif name=='gradients':
            # Separate runs so gradient logging does not contaminate timing.
            for act in ('relu','leaky_relu','tanh'):
                self.run(name,act,config(activation=act),diagnostics=True)
        else: raise ValueError(name)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--groups',nargs='+',choices=(*GROUPS,'ofat','all'),default=['all'])
    parser.add_argument('--output',type=Path,default=None,help='New/resumable output directory (historical full is protected)')
    parser.add_argument('--quick',action='store_true',help='4096 real rows; two epochs; not report results')
    parser.add_argument('--synthetic',action='store_true',help='384 synthetic rows; integration test only')
    parser.add_argument('--device',default='auto')
    parser.add_argument('--cpu-threads',type=int,default=2)
    args=parser.parse_args()
    if args.output is None:
        run_name = 'extended_smoke' if args.synthetic else ('extended_quick' if args.quick else 'extended_rerun')
        args.output = ROOT / 'results' / run_name
    runner=Runner(args.output,args.quick,args.synthetic,args.device,args.cpu_threads)
    for g in dict.fromkeys([g for token in args.groups for g in (GROUPS if token=='all' else (token,))]): runner.group(g)
    from plot_experiments import plot_all
    plot_all(args.output, root=ROOT)

if __name__=='__main__': main()
