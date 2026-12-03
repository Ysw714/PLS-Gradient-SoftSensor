# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
"""Fig6 all source candidates/choices; Fig7 common-coordinate responses."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LinearSegmentedColormap
from matplotlib.patches import Rectangle

O=Path(__file__).resolve().parent;R=O.parent;W=R.parent
sys.path.insert(0,'<LOCAL_PATH>')
from audit_panel_alignment import require_matplotlib_panel_alignment,audit_layout_manifest,exit_code,write_json_report
files=[W/'tcn_pls_attribution_20260919/source_frozen.json',R/'seed_extension/source_frozen.json',R/'seed_extension_43_44/source_frozen.json',R/'4.4_修改规划/七种子共同坐标响应.json']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
hashes={str(p):sha(p) for p in files}
old,e48,e43,response=[json.loads(p.read_text(encoding='utf-8')) for p in files]
seeds=list(range(43,50));lambdas=[0.,.1,1.,10.]
candidate_rows=[];matches=[]
for seed in seeds:
    src=old if seed in [45,46,47] else (e43 if seed in [43,44] else e48)
    records={r['key']:r for r in src['records'] if r['seed']==seed}
    historical=src is old
    base=next(r for r in records.values() if r['kind']==('baseline' if historical else 'erm'))
    bound=base['source_mse']+np.std(base['run_mse'],ddof=1)/np.sqrt(7)
    if historical:
        minimum=src['policies']['pls_minimum'][str(seed)];budget=src['policies']['pls_budget'][str(seed)]
        sensitivity=lambda r:r['sensitivity']
        energy=lambda r:r['common_full_gradient_energy']
        pairs=[p for p in src['matched_pairs'] if p['seed']==seed]
    else:
        choice=next(c for c in src['choices'] if c['seed']==seed and c['kind']=='pls')
        minimum=choice['minimum_key'];budget=choice['budget_key']
        sensitivity=lambda r:r['sensitivities']['pls']
        energy=lambda r:r['full_energy']
        pairs=[p for p in src['pairs'] if p['seed']==seed and p['kind'] in ['pca','global']]
    candidates=sorted([r for r in records.values() if r['kind'] in ['pls',base['kind']]],key=lambda r:r['strength'])
    assert [r['strength'] for r in candidates]==lambdas
    assert min(candidates,key=lambda r:(r['source_mse'],r['strength']))['key']==minimum
    valid=[r for r in candidates if r['source_mse']<=bound+1e-15]
    assert len(valid)==4
    assert min(valid,key=lambda r:(sensitivity(r),r['source_mse'],r['strength']))['key']==budget
    for c in candidates:
        candidate_rows.append({'seed':seed,'lambda':c['strength'],'key':c['key'],
            'mse_change_pct':100*(c['source_mse']/base['source_mse']-1),
            'sensitivity_retained_pct':100*sensitivity(c)/sensitivity(base),
            'minimum':c['key']==minimum,'budget':c['key']==budget,'eligible':True,
            'budget_upper_mse_change_pct':100*(bound/base['source_mse']-1)})
    # Reconstruct all42 control candidates from raw source MSE/energy, not target scores.
    for p in pairs:
        kind=p['control'] if historical else p['kind'];anchor=records[p['anchor']]
        cost=lambda r:100*(np.sqrt(r['source_mse']/base['source_mse'])-1)
        suppression=lambda r:100*(1-energy(r)/energy(base))
        checks=[]
        for r in records.values():
            if r['kind']!=kind:continue
            dc=cost(r)-cost(anchor);dh=suppression(r)-suppression(anchor)
            ok=bool(r['source_mse']<=bound+1e-15 and abs(dc)<=.1 and abs(dh)<=5)
            saved=next(c for c in p['candidates'] if c['key']==r['key'])
            assert ok==saved['eligible']
            np.testing.assert_allclose([dc,dh],[saved['cost_gap_pp'],saved['suppression_gap_pp']],rtol=0,atol=1e-10)
            checks.append({'key':r['key'],'lambda':r['strength'],'cost_gap_pp':float(dc),'suppression_gap_pp':float(dh),'eligible':ok,'distance':float((dc/.1)**2+(dh/5)**2)})
        assert len(checks)==3
        good=[c for c in checks if c['eligible']]
        chosen=min(good,key=lambda c:(c['distance'],c['lambda']))['key'] if good else None
        assert chosen==p['matched']
        matches.append({'seed':seed,'control':kind,'matched':chosen,'candidates':checks})
assert len(matches)==14 and sum(p['matched'] is not None for p in matches)==4
assert len(candidate_rows)==28
rr=response['rows'];assert len(rr)==28 and len({(r['seed'],r['method']) for r in rr})==28
for r in rr:
    src=old if r['seed'] in [45,46,47] else (e43 if r['seed'] in [43,44] else e48)
    if src is not old:
        b=next(v for v in src['records'] if v['key']==src['policies']['erm'][str(r['seed'])])
        v=next(v for v in src['records'] if v['key']==src['policies'][r['method']][str(r['seed'])])
        np.testing.assert_allclose([r['parallel_retained_pct'],r['perp_retained_pct']],
            [100*v['real_pls_parallel_energy']/b['real_pls_parallel_energy'],100*v['real_pls_perp_energy']/b['real_pls_perp_energy']],rtol=0,atol=1e-9)

mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','DejaVu Sans'],
    'font.size':8,'axes.labelsize':8,'xtick.labelsize':8,'ytick.labelsize':8,
    'axes.linewidth':.65,'axes.spines.top':False,'axes.spines.right':False,
    'axes.unicode_minus':False,'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})
teal='#167F74';ink='#34444D';grey='#87969F'

def export(fig,axes,tags,prefix):
    labels=[]
    for ax,tag in zip(axes,tags):
        labels.append(ax.text(-.18,1.06,f'({tag})',transform=ax.transAxes,fontsize=10,fontweight='bold',ha='left',va='bottom',color=ink))
    fig.canvas.draw()
    alignment=require_matplotlib_panel_alignment(fig,strict=True,panel_ids=tags)
    layout=alignment['layout']
    for panel,artist in zip(layout['panels'],labels):
        pt=fig.dpi_scale_trans.inverted().transform(artist.get_transform().transform(artist.get_position()))*72
        panel['panel_label']=artist.get_text().strip('()');panel['panel_label_anchor_pt']=pt.tolist()
    report=audit_layout_manifest(layout,require_panel_labels=True)
    write_json_report(report,O/(prefix+'_alignment.json'));assert exit_code(report,strict=True)==0
    fig.savefig(O/(prefix+'.pdf'));fig.savefig(O/(prefix+'.svg'));fig.savefig(O/(prefix+'.png'),dpi=600)
    fig.savefig(O/(prefix+'_preview.png'),dpi=300)
    for ax,tag in zip(axes,tags):
        fig.canvas.draw()
        bbox=ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted()).expanded(1.04,1.08)
        fig.savefig(O/(prefix+'_preview_'+tag+'.png'),dpi=300,bbox_inches=bbox)

# Fig6: all28 candidates in each metric, with source-only choices outlined.
fig,axes=plt.subplots(1,2,figsize=(7.2047244094,4.1338582677),dpi=300)  #183x105mm
fig.subplots_adjust(left=.105,right=.982,bottom=.19,top=.82,wspace=.28)
source_values=np.array([[next(r['mse_change_pct'] for r in candidate_rows if r['seed']==seed and r['lambda']==lam) for lam in lambdas] for seed in seeds])
sens_values=np.array([[next(r['sensitivity_retained_pct'] for r in candidate_rows if r['seed']==seed and r['lambda']==lam) for lam in lambdas] for seed in seeds])
maps=[LinearSegmentedColormap.from_list('source_cost',['#FAFBFC','#D5DFE5']),
      LinearSegmentedColormap.from_list('source_retention',['#D9EAE5','#FAFBFC'])]
for ax,values,title,cmap in zip(axes,[source_values,sens_values],['源验证MSE变化 / %','补空间敏感度保留率 / %'],maps):
    ax.imshow(values,aspect='auto',interpolation='nearest',cmap=cmap,norm=Normalize(vmin=float(values.min()),vmax=float(values.max())))
    ax.set_xticks(range(4),['0','0.1','1','10']);ax.set_yticks(range(7),[str(s) for s in seeds])
    ax.set_xlabel('约束系数 λ',labelpad=9);ax.set_ylabel('训练种子',labelpad=7)
    ax.set_title(title,fontsize=9,pad=16,color=ink);ax.tick_params(length=0,pad=7,colors=ink)
    for sp in ax.spines.values():sp.set_visible(False)
    ax.set_xticks(np.arange(-.5,4,1),minor=True);ax.set_yticks(np.arange(-.5,7,1),minor=True)
    ax.grid(which='minor',color='white',linewidth=2);ax.tick_params(which='minor',length=0)
    for i,seed in enumerate(seeds):
        for j,lam in enumerate(lambdas):
            r=next(r for r in candidate_rows if r['seed']==seed and r['lambda']==lam)
            if r['minimum']:ax.add_patch(Rectangle((j-.43,i-.40),.86,.80,fill=False,edgecolor=ink,linewidth=1.25,zorder=3))
            if r['budget']:ax.add_patch(Rectangle((j-.43,i-.40),.86,.80,fill=False,edgecolor=teal,linewidth=1.7,zorder=3))
            label=f"{values[i,j]:+.4f}" if title.startswith('源') else f"{values[i,j]:.2f}"
            ax.text(j,i,label,ha='center',va='center',fontsize=7.6,color=teal if r['budget'] else ink,fontweight='bold' if r['budget'] else 'normal')
export(fig,axes,['a','b'],'图6_七种子源侧选模')

# Fig7: full seven-seed responses in a common true-PLS coordinate system.
fig,axes=plt.subplots(1,2,figsize=(7.2047244094,3.7401574803),dpi=300)  #183x95mm
fig.subplots_adjust(left=.11,right=.982,bottom=.19,top=.82,wspace=.30)
methods=['global','pca','pls'];names=['全方向','PCA','本文方法'];cols=['#8498A1','#8A8193',teal]
markers=['o','s','^','v','D','P','X'];dx=np.linspace(-.25,.25,7);means={}
for ax,key,title in zip(axes,['parallel_retained_pct','perp_retained_pct'],['PLS空间内响应','PLS补空间响应']):
    ax.set_xlim(-.65,2.65);ax.set_ylim(0,112);ax.set_yticks([0,20,40,60,80,100])
    ax.set_xticks(range(3),names);ax.set_ylabel('相对ERM的能量保留率 / %',labelpad=7)
    ax.set_title(title,fontsize=9,pad=16,color=ink);ax.tick_params(length=3,pad=6,colors=ink)
    ax.axhline(100,color='#B8C2C8',lw=.8,ls=(0,(3,3)),zorder=0)
    means[key]={}
    for i,(method,color) in enumerate(zip(methods,cols)):
        vals=np.array([next(r[key] for r in rr if r['method']==method and r['seed']==seed) for seed in seeds])
        means[key][method]=float(vals.mean())
        for j,value in enumerate(vals):
            ax.scatter(i+dx[j],value,marker=markers[j],s=24,facecolor='white',edgecolor=color,linewidth=.9,zorder=3)
        ax.plot([i-.28,i+.28],[vals.mean(),vals.mean()],color=color,lw=1.7,zorder=2)
        ax.text(i,float(vals.max())+8,f'{vals.mean():.2f}',ha='center',va='center',fontsize=8,color=color,fontweight='bold' if method=='pls' else 'normal')
export(fig,axes,['a','b'],'图7_子空间响应分配')
assert all(sha(Path(p))==h for p,h in hashes.items())
(O/'图6图7数据与核验.json').write_text(json.dumps({'input_hashes':hashes,'source_candidates':candidate_rows,
    'table6_matching':matches,'response_rows':rr,'response_method_means':means,'all_source_choices_verified':True,
    'matching_candidate_checks':42,'matching_groups':14,'eligible_groups':4,'target_scores_used_for_matching':False,
    'all_source_files_unchanged':True,'new_training':0,'new_inference':0},ensure_ascii=False,indent=2),encoding='utf-8')
print('Exported Fig6/Fig7; verified28 PLS candidates,42 control candidates and14 matching groups.')
