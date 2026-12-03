# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
"""Seven-seed source-composition effects; all settings/seed points retained."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

O=Path(__file__).resolve().parent;F=O/'figure9';F.mkdir(exist_ok=True)
p=O/'summary.json';digest=hashlib.sha256(p.read_bytes()).hexdigest();summary=json.loads(p.read_text(encoding='utf-8'))
g=summary['groups']['all7'];assert g['seeds']==list(range(43,50))
assert json.loads((O/'verification.json').read_text(encoding='utf-8'))['passed']
with np.load(O/'main/trajectory_mse.npz') as z:
    mask=~np.isin(np.arange(21),[0,1,2,10,11])
    for name,fs in summary['settings'].items():
        vals={}
        for method in ['erm','pls','pca']:
            c=np.stack([z[f'{name}_{method}_{seed}'] for seed in g['seeds']]);vals[method]=np.sqrt(c[:,mask].mean((1,2)))
        for ctrl in ['erm','pca']:np.testing.assert_allclose(100*(1-vals['pls']/vals[ctrl]),g['comparisons'][name][ctrl]['per_seed_gain_pct'],rtol=0,atol=1e-9)

sys.path.insert(0,'<LOCAL_PATH>')
from audit_panel_alignment import require_matplotlib_panel_alignment,audit_layout_manifest,exit_code,write_json_report
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','DejaVu Sans'],
    'font.size':8,'axes.labelsize':7.6,'xtick.labelsize':7,'ytick.labelsize':8,
    'axes.linewidth':.65,'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False,
    'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})
teal='#167F74';grey='#8D989F';ink='#34444D';markers=['o','s','^','v','D','P','X']
specs=[('erm','common16_gain_pct','common16_gain_ci95','per_seed_gain_pct','相对ERM的未见收益','未见RMSE改善 / %'),
       ('pca','common16_gain_pct','common16_gain_ci95','per_seed_gain_pct','相对PCA的未见收益','未见RMSE改善 / %'),
       ('erm','own_known_cost_pct','known_cost_ci95','per_seed_known_cost_pct','相对ERM的已见变化','已见RMSE变化 / %')]
extent=[];cost_extent=[]
for ctrl,key,ci,seedkey,_,_ in specs:
    target=cost_extent if key=='own_known_cost_pct' else extent
    for name in ['S0','S1','S2']:
        r=g['comparisons'][name][ctrl];target.extend(r[ci]);target.extend(r[seedkey]);target.append(0.)
bound=float(np.ceil(max(abs(v) for v in extent)/5)*5+2)
clo,chi=float(min(cost_extent)),float(max(cost_extent));pad=max((chi-clo)*.15,.015)
limits=[(-bound,bound),(-bound,bound),(clo-pad,chi+pad)]
fig,axes=plt.subplots(1,3,figsize=(7.2047244094,3.6220472441),dpi=300) #183x92mm
fig.subplots_adjust(left=.092,right=.987,bottom=.20,top=.79,wspace=.29)
labels=[];export=[]
for ax,(ctrl,key,ci,seedkey,title,xlabel),lim,tag in zip(axes,specs,limits,'abc'):
    ax.set_xlim(*lim);ax.set_ylim(-.5,2.68);ax.set_yticks([2,1,0],['S0','S1','S2'])
    ax.xaxis.set_major_locator(MaxNLocator(nbins=3));ax.tick_params(axis='x',length=3,pad=5,colors=ink)
    ax.tick_params(axis='y',length=0,pad=5,colors=ink);ax.spines['left'].set_visible(False)
    ax.axvline(0,color='#BAC4CA',lw=.75,ls=(0,(3,3)),zorder=0)
    for y in [.5,1.5]:ax.axhline(y,color='#E9EDEF',lw=.6,zorder=0)
    for i,name in enumerate(['S0','S1','S2']):
        y=2-i;r=g['comparisons'][name][ctrl];center=r[key];low,high=r[ci]
        assert lim[0]<min([low]+r[seedkey]) and lim[1]>max([high]+r[seedkey])
        for j,(v,dy) in enumerate(zip(r[seedkey],np.linspace(-.32,.04,7))):
            ax.scatter(v,y+dy,s=17,marker=markers[j],facecolor='white',edgecolor=grey,linewidth=.7,zorder=3)
        ax.errorbar(center,y+.19,xerr=[[center-low],[high-center]],fmt='D',color=teal,ecolor=teal,
                    markersize=4.2,elinewidth=1.15,capsize=2,capthick=.8,zorder=4)
        ax.text(.97,y+.19,f'{center:+.3f}' if key=='own_known_cost_pct' else f'{center:+.2f}',
                transform=ax.get_yaxis_transform(),fontsize=7.5,color=teal,ha='right',va='center')
        export.append({'setting':name,'comparator':ctrl,'metric':key,'mean':center,'ci95':[low,high],'per_seed':r[seedkey]})
    ax.set_title(title,fontsize=8,pad=17,color=ink);ax.set_xlabel(xlabel,labelpad=9)
    labels.append(ax.text(-.13,1.10,f'({tag})',transform=ax.transAxes,ha='left',va='bottom',fontsize=10,fontweight='bold',color=ink))
fig.canvas.draw();al=require_matplotlib_panel_alignment(fig,strict=True,panel_ids=list('abc'));layout=al['layout']
for panel,artist in zip(layout['panels'],labels):
    xy=fig.dpi_scale_trans.inverted().transform(artist.get_transform().transform(artist.get_position()))*72
    panel['panel_label']=artist.get_text().strip('()');panel['panel_label_anchor_pt']=xy.tolist()
al=audit_layout_manifest(layout,require_panel_labels=True);write_json_report(al,F/'alignment.json');assert exit_code(al,strict=True)==0
prefix=F/'图9_源工况组成敏感性_七种子'
fig.savefig(prefix.with_suffix('.pdf'));fig.savefig(prefix.with_suffix('.svg'));fig.savefig(prefix.with_suffix('.png'),dpi=600)
fig.savefig(F/'preview.png',dpi=300)
assert hashlib.sha256(p.read_bytes()).hexdigest()==digest
(F/'figure_data_and_verification.json').write_text(json.dumps({'summary_sha256':digest,'rows':export,'seed_order':g['seeds'],
    'all63_seed_points_retained':True,'all9_intervals_retained':True,'common16_used_for_unseen':True,
    'own_source_faults_used_for_known':True,'shared_unseen_limits':limits[0],'known_limits':limits[2],
    'dimensions_mm':[183,92]},ensure_ascii=False,indent=2),encoding='utf-8')
print('FIGURE9_EXPORTED',flush=True)
