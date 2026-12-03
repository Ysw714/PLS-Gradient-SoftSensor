# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
from common_strength import *
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator,FormatStrFormatter
e=json.loads((OUT/'evaluation.json').read_text(encoding='utf-8'))
df=pd.DataFrame(e['aggregate']);main=df[(df.rule=='mean')&(df.subset=='unseen')].copy()
diag=pd.DataFrame([{k:v for k,v in a.items() if k!='finite_difference'} for a in e['diagnostics']])
main=main.merge(diag[['key','gradient_total','gradient_parallel','gradient_complement']],on='key')
main['source_rmse']=np.sqrt(main.source_mse)
main.to_csv(OUT/'tradeoff.csv',index=False,encoding='utf-8-sig')
pipe=pd.DataFrame(e['pipeline']);pipe.to_csv(OUT/'selected_pipeline.csv',index=False,encoding='utf-8-sig')
colors={'global':'#0072B2','random':'#E69F00','quality':'#009E73'}
fig,axs=plt.subplots(2,3,figsize=(14,8),layout='constrained')
for i,seed in enumerate([43,44]):
    sub=main[main.seed==seed];b=sub[sub.kind=='baseline'].iloc[0]
    for kind,c in colors.items():
        a=sub[sub.kind==kind].sort_values('strength')
        for j,x in enumerate(['strength','source_rmse','gradient_total']):
            axs[i,j].plot(a[x],a.rmse,'o-',color=c,label=kind)
            if j>0:
                for _,r in a[a.strength==10].iterrows():axs[i,j].annotate('10',(r[x],r.rmse),xytext=(4,4),textcoords='offset points',fontsize=8)
    for j,x in enumerate(['strength','source_rmse','gradient_total']):
        ax=axs[i,j];ax.set_ylabel(f'Seed {seed}: unseen RMSE');ax.grid(alpha=.2)
        if j==0:ax.axhline(b.rmse,color='black',ls='--',label='baseline');ax.set_xscale('log')
        else:ax.scatter([b[x]],[b.rmse],color='black',marker='*',s=100,label='baseline')
        ax.set_xlabel(['Penalty strength (lambda)','Source validation RMSE (normalized y)','Source mean squared gradient norm'][j])
        if j==1:ax.xaxis.set_major_locator(MaxNLocator(4));ax.xaxis.set_major_formatter(FormatStrFormatter('%.4f'))
        ax.legend(fontsize=8)
fig.suptitle('Development evaluation: fixed grid, seeds 43/44; annotations = lambda')
fig.savefig(OUT/'tradeoff.png',dpi=180);fig.savefig(OUT/'tradeoff.svg');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
for ax,seed in zip(axs,[43,44]):
    sub=main[main.seed==seed];b=sub[sub.kind=='baseline'].iloc[0]
    for j,(kind,c) in enumerate(colors.items()):
        r=sub[(sub.kind==kind)&(sub.strength==10)].iloc[0]
        values=[100*r.gradient_parallel/b.gradient_parallel,100*r.gradient_complement/b.gradient_complement]
        ax.bar(np.arange(2)+(j-1)*.23,values,width=.23,color=c,label=kind)
    ax.axhline(100,color='black',ls='--',lw=1);ax.set_xticks([0,1],['PLS subspace','PLS complement'])
    ax.set_ylabel('Gradient energy / baseline (%)');ax.set_title(f'Seed {seed}, lambda = 10');ax.legend();ax.set_ylim(0,115)
fig.suptitle('Source validation sensitivity: preserved response is not causal proof')
fig.savefig(OUT/'sensitivity_retention.png',dpi=180);fig.savefig(OUT/'sensitivity_retention.svg');plt.close(fig)
comparisons=[]
with np.load(OUT/'predictions.npz') as d:
    rng=np.random.default_rng(20260919);draws=rng.integers(0,10,size=(2000,10))
    for rule in ['mean','worst']:
        bymethod={}
        for method in ['baseline','global','random','quality']:
            arrays=[]
            for seed in [43,44]:
                if method=='baseline':key=f's{seed}_baseline_l0_{rule}'
                else:key=next(a['key'] for a in e['pipeline'] if a['rule']==rule and a['seed']==seed and a['method']==method)
                arrays.append([base.mse(d[key][(d['run']==run)&~np.isin(d['fault'],[0,1,10])],d['y'][(d['run']==run)&~np.isin(d['fault'],[0,1,10])]) for run in range(101,111)])
            bymethod[method]=np.array(arrays)
        for control in ['baseline','global','random']:
            q=bymethod['quality'];b=bymethod[control]
            gain=100*(1-np.sqrt(q.mean(1)).mean()/np.sqrt(b.mean(1)).mean())
            dist=[100*(1-np.sqrt(q[:,ids].mean(1)).mean()/np.sqrt(b[:,ids].mean(1)).mean()) for ids in draws]
            comparisons.append(dict(rule=rule,control=control,gain_pct=float(gain),conditional_bootstrap95_pct=np.quantile(dist,[.025,.975]).tolist(),seed_gains_pct=(100*(1-np.sqrt(q.mean(1))/np.sqrt(b.mean(1)))).tolist()))
save('analysis.json',dict(selected_comparisons=comparisons,scope='Conditional fixed-model paired Run resampling. Two seeds, overlapping known source model-selection history. Not independent confirmation or seed-population confidence.'))
print(main[['seed','kind','strength','source_rmse','rmse','gradient_total']].to_string(index=False))
print(pipe[(pipe.rule=='mean')&(pipe.subset=='unseen')][['seed','method','strength','chosen_kind','rmse']].to_string(index=False))
print(json.dumps(comparisons,indent=2))
