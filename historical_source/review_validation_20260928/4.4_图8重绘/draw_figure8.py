# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
"""Seven-seed true-vs-mismatched PLS comparisons in two exposed batches."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt

O=Path(__file__).resolve().parent;D=O.parent/'seed_extension_43_44'
paths=[D/'summary.json']+[D/b/'combined7_cubes.npz' for b in ['main','later']]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
hashes={str(p):sha(p) for p in paths}
s=json.loads(paths[0].read_text(encoding='utf-8'));seeds=list(range(43,50));perm=[s['seed_order'].index(seed) for seed in seeds]
known=np.isin(np.arange(21),[0,1,10]);draws=np.random.default_rng(2026092803).integers(0,10,(2000,10));data={}
for batch,path in zip(['main','later'],paths[1:]):
    group=s['batches'][batch]['groups']['all7']
    with np.load(path) as z:cubes={k:z[k][perm] for k in ['pls','q1','q2','q3']}
    assert all(c.shape==(7,21,10) and np.isfinite(c).all() for c in cubes.values())
    rmse={k:np.sqrt(c[:,~known].mean((1,2))) for k,c in cubes.items()}
    boot={k:np.sqrt(c[:,~known].mean(1)[:,draws].mean(2)).mean(0) for k,c in cubes.items()}
    data[batch]={}
    for k in ['q1','q2','q3']:
        gain=100*(1-rmse['pls']/rmse[k]);mean=100*(1-rmse['pls'].mean()/rmse[k].mean())
        ci=np.quantile(100*(1-boot['pls']/boot[k]),[.025,.975])
        stored=group['PLS_vs'][k]
        np.testing.assert_allclose(gain,np.array(stored['per_seed_unseen_gain_pct'])[perm],rtol=0,atol=1e-10)
        np.testing.assert_allclose(ci,stored['unseen_gain_ci95'],rtol=0,atol=1e-10)
        assert abs(mean-stored['unseen_gain_pct'])<1e-10
        data[batch][k]={'mean_gain_pct':float(mean),'per_seed_gain_pct':gain.tolist(),'ci95':ci.tolist()}

sys.path.insert(0,'<LOCAL_PATH>')
from audit_panel_alignment import require_matplotlib_panel_alignment,audit_layout_manifest,exit_code,write_json_report
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','DejaVu Sans'],
    'font.size':8,'axes.labelsize':8,'xtick.labelsize':7.5,'ytick.labelsize':8,
    'axes.linewidth':.65,'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False,
    'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})
teal='#167F74';grey='#8D989F';ink='#34444D';markers=['o','s','^','v','D','P','X']
fig,axes=plt.subplots(1,2,figsize=(7.2047244094,3.7007874016),dpi=300) #183x94mm
fig.subplots_adjust(left=.14,right=.982,bottom=.22,top=.81,wspace=.52)
labels=[]
for ax,batch,title,tag in zip(axes,['main','later'],['主评价（221—230）','后续记录（231—240）'],['a','b']):
    ax.set_xlim(-13,27);ax.set_ylim(-.55,2.65);ax.set_xticks([-10,0,10,20])
    ax.set_yticks([2,1,0],['错配PLS 1','错配PLS 2','错配PLS 3'])
    ax.tick_params(axis='y',length=0,pad=7,colors=ink);ax.tick_params(axis='x',length=3,pad=5,colors=ink)
    ax.spines['left'].set_visible(False)
    ax.axvline(0,color='#B9C2C7',lw=.8,ls=(0,(3,3)),zorder=0)
    for y in [.5,1.5]:ax.axhline(y,color='#E9EDEF',lw=.6,zorder=0)
    for i,k in enumerate(['q1','q2','q3']):
        y=2-i;r=data[batch][k]
        for j,(value,dy) in enumerate(zip(r['per_seed_gain_pct'],np.linspace(-.32,.04,7))):
            assert -13<value<27
            ax.scatter(value,y+dy,marker=markers[j],s=20,facecolor='white',edgecolor=grey,linewidth=.75,zorder=3)
        low,high=r['ci95'];m=r['mean_gain_pct']
        ax.errorbar(m,y+.19,xerr=[[m-low],[high-m]],fmt='D',color=teal,ecolor=teal,markersize=4.6,
                    elinewidth=1.25,capsize=2.5,capthick=.85,zorder=4)
        ax.text(26.2,y+.19,f'{m:+.2f}',fontsize=8,color=teal,ha='right',va='center')
    ax.set_xlabel('未见RMSE相对改善 / %',labelpad=9)
    ax.set_title(title,fontsize=9,pad=16,color=ink)
    labels.append(ax.text(-.30,1.09,f'({tag})',transform=ax.transAxes,fontsize=10,fontweight='bold',ha='left',va='bottom',color=ink))
fig.canvas.draw();al=require_matplotlib_panel_alignment(fig,strict=True,panel_ids=['a','b']);layout=al['layout']
for panel,artist in zip(layout['panels'],labels):
    anchor=fig.dpi_scale_trans.inverted().transform(artist.get_transform().transform(artist.get_position()))*72
    panel['panel_label']=artist.get_text().strip('()');panel['panel_label_anchor_pt']=anchor.tolist()
al=audit_layout_manifest(layout,require_panel_labels=True);write_json_report(al,O/'alignment.json');assert exit_code(al,strict=True)==0
prefix=O/'图8_真实PLS相对错配方向的预测收益'
fig.savefig(prefix.with_suffix('.pdf'));fig.savefig(prefix.with_suffix('.svg'));fig.savefig(prefix.with_suffix('.png'),dpi=600)
fig.savefig(O/'preview.png',dpi=300)
assert all(sha(Path(p))==h for p,h in hashes.items())
(O/'图8数据与核验.json').write_text(json.dumps({'input_hashes':hashes,'seed_order':seeds,'data':data,
    'all42_seed_points_retained':True,'all6_intervals_and_estimates_recomputed':True,
    'matched_lambda1_models_not_used':True,'source_files_unchanged':True,
    'new_training':0,'new_inference':0,'size_mm':[183,94]},ensure_ascii=False,indent=2),encoding='utf-8')
print('Figure8 exported;42 seed points and6 conditional intervals verified.')
