# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
"""Seven-seed source tradeoff scatter: replace numeric-grid Fig6."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

O=Path(__file__).resolve().parent
p=O/'图6图7数据与核验.json';digest=hashlib.sha256(p.read_bytes()).hexdigest()
data=json.loads(p.read_text(encoding='utf-8'));rows=data['source_candidates']
assert len(rows)==28 and all(r['eligible'] for r in rows)
sys.path.insert(0,'<LOCAL_PATH>')
from audit_panel_alignment import require_matplotlib_panel_alignment,audit_layout_manifest,exit_code,write_json_report
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','DejaVu Sans'],
 'font.size':8,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'axes.linewidth':.65,
 'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False,
 'pdf.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white','legend.frameon':False})
teal='#167F74';grey='#95A2AA';blue='#547995';ink='#34444D'
fig,grid=plt.subplots(2,4,figsize=(7.2047244094,5.4330708661),dpi=300) #183x138mm
fig.subplots_adjust(left=.095,right=.98,bottom=.14,top=.89,wspace=.30,hspace=.55)
axes=list(grid.ravel());plots=axes[:7];legend_ax=axes[7];legend_ax.axis('off');labels=[]
for ax,seed,tag in zip(plots,range(43,50),'abcdefg'):
    rr=sorted([r for r in rows if r['seed']==seed],key=lambda r:r['lambda'])
    assert len(rr)==4 and sum(r['minimum'] for r in rr)==1 and sum(r['budget'] for r in rr)==1
    ax.set_xlim(-.035,.255);ax.set_ylim(-10,120)
    ax.set_xticks([0,.1,.2]);ax.set_yticks([0,50,100]);ax.tick_params(length=2.8,pad=3,colors=ink)
    ax.axhline(100,color='#DAE0E3',lw=.65,ls=(0,(3,3)),zorder=0)
    ax.axvline(0,color='#E4E8EB',lw=.55,ls=(0,(3,3)),zorder=0)
    for r in rr:
        x,y=r['mse_change_pct'],r['sensitivity_retained_pct']
        assert -.035<x<.255 and -10<y<120
        ax.scatter(x,y,s=20,color=grey,edgecolor='white',linewidth=.4,zorder=3)
        if r['minimum']:
            ax.scatter(x,y,s=64,facecolor='none',edgecolor=blue,linewidth=1.3,zorder=4)
        if r['budget']:
            ax.scatter(x,y,s=38,marker='D',facecolor=teal,edgecolor=teal,linewidth=.5,zorder=5)
        if r['lambda']==0:dx,dy,ha=6,9,'left'
        elif r['lambda']==.1:dx,dy,ha=8,-7,'left'
        elif r['lambda']==1:dx,dy,ha=7,7,'left'
        elif x>.18:dx,dy,ha=-5,11,'right'
        else:dx,dy,ha=6,11,'left'
        ax.annotate(f"λ={r['lambda']:g}",(x,y),xytext=(dx,dy),textcoords='offset points',
                    ha=ha,va='center',fontsize=7,color=teal if r['budget'] else ink,
                    fontweight='bold' if r['budget'] else 'normal')
    ax.set_title(f'Seed {seed}',fontsize=8.7,pad=12,color=ink)
    labels.append(ax.text(-.05,1.045,f'({tag})',transform=ax.transAxes,ha='left',va='bottom',fontsize=9,fontweight='bold',color=ink))
fig.supxlabel('源验证MSE相对ERM的变化 / %',fontsize=8.5,y=.045,color=ink)
fig.supylabel('PLS补空间敏感度保留率 / %',fontsize=8.5,x=.013,color=ink)
handles=[Line2D([],[],marker='o',ms=4,color=grey,ls='none',label='候选模型'),
         Line2D([],[],marker='o',ms=7,mfc='none',mec=blue,mew=1.3,ls='none',label='最小源MSE选择'),
         Line2D([],[],marker='D',ms=5.5,color=teal,ls='none',label='源精度预算选择')]
legend_ax.legend(handles=handles,loc='center',fontsize=7.6,handlelength=1.4,labelspacing=1.5,handletextpad=.6,borderaxespad=0)
fig.canvas.draw()
al=require_matplotlib_panel_alignment(fig,axes=plots,panel_ids=list('abcdefg'),exclude_axes=[legend_ax],strict=True)
layout=al['layout']
for item,artist in zip(layout['panels'],labels):
    pos=fig.dpi_scale_trans.inverted().transform(artist.get_transform().transform(artist.get_position()))*72
    item['panel_label']=artist.get_text().strip('()');item['panel_label_anchor_pt']=pos.tolist()
al=audit_layout_manifest(layout,require_panel_labels=True);write_json_report(al,O/'图6_散点版_alignment.json');assert exit_code(al,strict=True)==0
prefix=O/'图6_七种子源侧选模_散点版'
fig.savefig(prefix.with_suffix('.pdf'));fig.savefig(prefix.with_suffix('.svg'));fig.savefig(prefix.with_suffix('.png'),dpi=600)
fig.savefig(O/'图6_散点版_preview.png',dpi=300)
fig.canvas.draw()
boxes=[ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted()).expanded(1.06,1.08) for ax in plots]
for box,tag in zip(boxes,'abcdefg'):
    fig.savefig(O/f'图6_散点版_preview_{tag}.png',dpi=300,bbox_inches=box)
assert hashlib.sha256(p.read_bytes()).hexdigest()==digest
(O/'图6_散点版_数据核对.json').write_text(json.dumps({'source_sha256':digest,'rows':rows,'all28_candidates_retained':True,
 'shared_xlim':[-.035,.255],'shared_ylim':[-10,120],'dimensions_mm':[183,138],
 'budget_thresholds_outside_zoomed_region':all(r['budget_upper_mse_change_pct']>.255 for r in rows),
 'legend_axis_excluded_from_plot_alignment':True,'new_training':0,'new_inference':0},ensure_ascii=False,indent=2),encoding='utf-8')
print('Exported seven-panel source-scatter Fig6; all28 candidates retained.')
