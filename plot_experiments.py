"""Regenerate report figures from CSVs without training."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from iot_ids import BASELINE

ROOT=Path(__file__).resolve().parent
BLUE, ORANGE, PURPLE, GREEN = '#1f4e79','#d97706','#8055a5','#21867a'
COLORS=[BLUE,ORANGE,PURPLE,GREEN]
plt.rcParams.update({'font.family':'serif','font.size':9,'axes.titlesize':10,'axes.labelsize':9,
                     'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'axes.linewidth':.8,
                     'lines.linewidth':1.5,'lines.markersize':4,'pdf.fonttype':42,'ps.fonttype':42})


def save(fig, folder, name):
    folder.mkdir(parents=True,exist_ok=True)
    for ax in fig.axes:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='y',linestyle='--',linewidth=.5,alpha=.35)
        ax.set_axisbelow(True)
    fig.savefig(folder/f'{name}.pdf',bbox_inches='tight',pad_inches=.05)
    fig.savefig(folder/f'{name}.png',dpi=300,bbox_inches='tight',pad_inches=.05)
    plt.close(fig)


def figure7(records, histories, folder, label_col='varied'):
    def row(**changes):
        cfg={**BASELINE,**changes}
        mask=np.ones(len(records),dtype=bool)
        for k,v in cfg.items():
            mask &= np.isclose(records[k].astype(float),v,rtol=0,atol=1e-10) if isinstance(v,(int,float)) else records[k].eq(v).to_numpy()
        selected=records.loc[mask]
        if len(selected)!=1: raise ValueError(f'Expected one OFAT record for {cfg}; found {len(selected)}')
        return selected.iloc[0]
    fig,ax=plt.subplots(2,2,figsize=(7.1,4.7),layout='constrained')
    rates=[1e-4,1e-3,1e-2]
    for opt,c,m in [('adam',BLUE,'o'),('sgd',ORANGE,'s')]:
        ax[0,0].plot(rates,[row(optimizer=opt,lr=lr).val_macro_f1 for lr in rates],color=c,marker=m,label=opt.upper())
    ax[0,0].set(xscale='log',xticks=rates,xticklabels=[r'$10^{-4}$',r'$10^{-3}$',r'$10^{-2}$'],xlabel='Learning rate',ylabel='Validation Macro F1',title='(a) Optimizer and learning rate',ylim=(0,.8))
    ax[0,0].legend(loc='lower right')
    for lr,c,m in zip(rates,[PURPLE,BLUE,ORANGE],['^','o','s']):
        r=row(lr=lr); h=histories[histories[label_col].eq(r[label_col])].sort_values('epoch')
        if h.empty: raise ValueError(f'Missing history for {r[label_col]}')
        ax[0,1].plot(h.epoch,h.val_macro_f1,color=c,marker=m,markevery=2,label=rf'$\eta=10^{{{int(np.log10(lr))}}}$')
        best=h[h.epoch.eq(r.best_epoch)]
        ax[0,1].scatter(best.epoch,best.val_macro_f1,marker='*',s=65,color=c,zorder=5)
    ax[0,1].set(xlabel='Epoch',ylabel='Validation Macro F1',title='(b) Learning curves (Adam)')
    ax[0,1].xaxis.set_major_locator(MaxNLocator(integer=True,nbins=5)); ax[0,1].legend(loc='lower right')
    for a,key,values,title,xlab in [(ax[1,0],'n_neurons',[64,128,256,512],'(c) Width and model capacity','Neurons per hidden layer'),(ax[1,1],'dropout',[0.,.2,.3,.5],'(d) Dropout and regularisation','Dropout probability')]:
        rs=[row(**{key:v}) for v in values]
        for metric,c,m,ls,lab in [('train_macro_f1',BLUE,'o','-','Training'),('val_macro_f1',ORANGE,'s','--','Validation')]:
            a.plot(values,[r[metric] for r in rs],color=c,marker=m,linestyle=ls,label=lab)
        a.set(xlabel=xlab,ylabel='Macro F1',title=title)
        if key=='n_neurons': a.set_xscale('log',base=2)
        a.set_xticks(values,[str(v) for v in values]); a.legend()
    ymin=min(ax[1,0].get_ylim()[0],ax[1,1].get_ylim()[0]); ymax=max(ax[1,0].get_ylim()[1],ax[1,1].get_ylim()[1])
    for a in ax[1]: a.set_ylim(ymin,ymax)
    save(fig,folder,'Fig7_hyperparameter_analysis')


def plot_archive(root=ROOT, force=False):
    archive=root/'original'/'results'; folder=root/'results'/'archived_figures'
    # The report figures are historical evidence. Reuse unless explicitly regenerated.
    if not force and all((folder/f'Fig7_hyperparameter_analysis.{ext}').is_file() for ext in ('pdf','png')):
        return folder
    figure7(pd.read_csv(archive/'experiment_results.csv'),pd.read_csv(archive/'ofat_epoch_history.csv'),folder)
    return folder


def bars(ax, df, value, labels, ticks, ylabel, title='', dots=False):
    g=df.groupby('label')[value].agg(['mean','std','count']).reindex(labels)
    x=np.arange(len(labels))
    ax.bar(x,g['mean'],yerr=g['std'].fillna(0),capsize=3,color=[COLORS[i%4] for i in x])
    if dots:
        for i,n in enumerate(labels):
            v=df[df.label.eq(n)][value]; ax.scatter(np.linspace(i-.12,i+.12,len(v)),v,s=12,color='black',zorder=4)
    ax.set(xticks=x,xticklabels=ticks,ylabel=ylabel,title=title)
    return g


def plot_all(output,root=ROOT):
    output=Path(output); folder=output/'figures'; folder.mkdir(parents=True,exist_ok=True)
    plot_archive(root)
    if not (output/'summary.csv').exists(): return
    s=pd.read_csv(output/'summary.csv'); h=pd.read_csv(output/'epoch_history.csv')
    def subset(group): return s[s.group.eq(group)].copy(),h[h.group.eq(group)].copy()
    a,b=subset('ofat')
    a=a[a.label.ne('best of each factor')]; b=b[b.label.ne('best of each factor')]
    if len(a)==16: figure7(a,b,folder,label_col='label')
    a,b=subset('extended')
    if len(a):
        fig,axes=plt.subplots(1,2,figsize=(7.1,2.7),layout='constrained')
        for i,(label,g) in enumerate(b.groupby('label',sort=False)):
            g=g.sort_values('epoch')
            for ax,key in zip(axes,['train_loss','val_macro_f1']): ax.plot(g.epoch,g[key],label=label,color=COLORS[i%4])
        for ax,yl,title in zip(axes,['Training cross-entropy','Validation Macro F1'],['(a) Optimisation','(b) Predictive performance']):
            ax.set(xlabel='Epoch',ylabel=yl,title=title)
            if b.epoch.max()>15: ax.axvline(15,color='gray',linestyle=':',label='Original cap' if ax is axes[0] else None)
            ax.legend(fontsize=7)
        save(fig,folder,'Fig_extended_convergence')
        pred=pd.read_csv(output/'prediction_counts.csv'); pred=pred[(pred.group=='extended') & (pred.target=='DDoS')]
        fig,ax=plt.subplots(figsize=(3.55,2.65),layout='constrained')
        for i,(label,g) in enumerate(pred.groupby('label',sort=False)): ax.plot(g.epoch,g.predicted_fraction,color=COLORS[i%4],label=label)
        ax.set(xlabel='Epoch',ylabel='Fraction predicted DDoS',ylim=(0,1.04)); ax.legend(fontsize=7)
        save(fig,folder,'Fig_majority_collapse')
    a,b=subset('factorial')
    if len(a):
        pivot=a.pivot(index='n_neurons',columns='dropout',values='val_macro_f1').reindex(index=[64,128,512],columns=[0.,.2,.5]); pivot.to_csv(output/'width_dropout_matrix.csv')
        fig,ax=plt.subplots(figsize=(3.55,2.8),layout='constrained')
        im=ax.imshow(pivot.values,aspect='auto',cmap='Blues'); fig.colorbar(im,ax=ax,label='Validation Macro F1')
        ax.set(xticks=range(3),xticklabels=['0','0.2','0.5'],yticks=range(3),yticklabels=['64','128','512'],xlabel='Dropout probability',ylabel='Neurons per layer')
        for i in range(3):
            for j in range(3):
                v=pivot.iloc[i,j]; ax.text(j,i,f'{v:.4f}' if np.isfinite(v) else 'Pending',ha='center',va='center',color='white' if np.isfinite(v) and v>(im.norm.vmin+im.norm.vmax)/2 else 'black',fontsize=8)
        save(fig,folder,'Fig_width_dropout_interaction')
    a,b=subset('matched')
    if len(a):
        a=a.sort_values('n_layers'); fig,ax=plt.subplots(figsize=(3.55,2.6),layout='constrained')
        ax.plot(a.n_layers,a.train_macro_f1,marker='o',label='Training',color=BLUE); ax.plot(a.n_layers,a.val_macro_f1,marker='s',label='Validation',color=ORANGE,linestyle='--')
        ax.set(xticks=a.n_layers,xticklabels=[f'{d} ({p:,})' for d,p in zip(a.n_layers,a.n_parameters)],xlabel='Hidden layers (parameters)',ylabel='Macro F1'); ax.legend()
        save(fig,folder,'Fig_parameter_matched_depth')
    a,b=subset('seeds')
    if len(a):
        labels=[n for n in ['relu','leaky_relu','tanh'] if n in set(a.label)]; ticks=[{'relu':'ReLU','leaky_relu':'Leaky ReLU','tanh':'Tanh'}[n] for n in labels]
        fig,ax=plt.subplots(figsize=(3.55,2.6),layout='constrained'); agg=bars(ax,a,'val_macro_f1',labels,ticks,'Validation Macro F1',dots=True); agg.to_csv(output/'activation_seed_summary.csv')
        save(fig,folder,'Fig_activation_multi_seed')
    a,b=subset('architecture')
    if len(a):
        names=['MLP','Embedding + pooling','Attention (1)','Attention (2)']; short=['MLP','Embed\n+ pool','Attn\n1 block','Attn\n2 blocks']
        labels=[n for n in names if n in set(a.label)]; ticks=[short[names.index(n)] for n in labels]
        metrics=['val_macro_f1','n_parameters','fit_seconds','update_seconds','update_seconds_per_epoch','epochs_run']
        a.groupby('label')[metrics].agg(['mean','std','count']).reindex(labels).to_csv(output/'architecture_summary.csv')
        fig,ax=plt.subplots(figsize=(4.5,2.8),layout='constrained'); bars(ax,a,'val_macro_f1',labels,ticks,'Validation Macro F1',dots=True); save(fig,folder,'Fig_architecture_ablation')
        if (output/'inference_timing.csv').exists():
            t=pd.read_csv(output/'inference_timing.csv'); t=t[t.group.eq('architecture')]
            t.groupby(['label','requested_batch_size'])[['latency_p50_ms','latency_p95_ms','throughput_samples_s']].agg(['mean','std','count']).to_csv(output/'inference_summary.csv')
            fig,axes=plt.subplots(2,2,figsize=(7.1,4.9),layout='constrained')
            panels=[(axes[0,0],a,'fit_seconds','(a) Total fit time','Time (s)'),(axes[0,1],a,'update_seconds_per_epoch','(b) Training updates per epoch','Time (s)'),(axes[1,0],t[t.requested_batch_size.eq(1)],'latency_p50_ms','(c) Batch-1 forward latency','Median latency (ms)'),(axes[1,1],t[t.requested_batch_size.eq(1024)],'throughput_samples_s','(d) Batched inference throughput','Samples/s')]
            for ax,df,col,title,ylabel in panels: bars(ax,df,col,labels,ticks,ylabel,title)
            save(fig,folder,'Fig_model_timing_comparison')
            fig,ax=plt.subplots(figsize=(3.55,2.65),layout='constrained'); x=np.arange(len(labels)); g=t[t.requested_batch_size.eq(1)].groupby('label')[['latency_p50_ms','latency_p95_ms']].mean().reindex(labels)
            ax.bar(x-.18,g.latency_p50_ms,.36,color=BLUE,label='p50'); ax.bar(x+.18,g.latency_p95_ms,.36,color=ORANGE,label='p95'); ax.set(xticks=x,xticklabels=ticks,ylabel='Batch-1 forward latency (ms)'); ax.legend()
            save(fig,folder,'Fig_inference_latency_percentiles')
    a,b=subset('gradients')
    if len(a) and (output/'gradient_history.csv').exists():
        g=pd.read_csv(output/'gradient_history.csv'); g=g[g.group.eq('gradients')]
        fig,axes=plt.subplots(1,2,figsize=(7.1,2.7),layout='constrained')
        for i,(label,q) in enumerate(g.groupby('label',sort=False)):
            layers=list(q.layer.drop_duplicates()); p=q.pivot(index='epoch',columns='layer',values='grad_rms')
            axes[0].plot(p.index,p[layers[0]],color=COLORS[i],label=label); axes[1].plot(p.index,p[layers[0]]/p[layers[-1]].replace(0,np.nan),color=COLORS[i],label=label)
        axes[0].set(xlabel='Epoch',ylabel='First-layer gradient RMS',yscale='log',title='(a) Gradient magnitude'); axes[1].set(xlabel='Epoch',ylabel='First / last gradient RMS',yscale='log',title='(b) Relative gradient magnitude'); axes[0].legend(); axes[1].legend()
        save(fig,folder,'Fig_gradient_propagation')
    print('Figures saved in',folder)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--output',type=Path,default=ROOT/'results'/'extended_rerun'); p.add_argument('--archive-only',action='store_true'); a=p.parse_args()
    if a.archive_only: print(plot_archive(force=True))
    else: plot_all(a.output)
