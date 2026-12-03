# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
"""Separate original3, added4, and complete7 source-composition results."""
from pathlib import Path
import json
import numpy as np
O=Path(__file__).resolve().parent;W=O.parents[1]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def table(h,rows):return '\n'.join(['|'+'|'.join(h)+'|','|'+'|'.join(['---']*len(h))+'|']+['|'+'|'.join(map(str,r))+'|' for r in rows])+'\n'
p=read(O/'protocol.json');settings={'S0':[0,1,10],**p['settings']};seeds=list(range(43,50));common=np.isin(np.arange(21),p['primary_target_faults'])
assert common.sum()==16
with np.load(O/'main/trajectory_mse.npz') as z:cubes={k:z[k] for k in z.files}
groups={};draws=np.random.default_rng(20260919).integers(0,10,(2000,10))
for group,ids in [('original3',[45,46,47]),('additional4',[43,44,48,49]),('all7',seeds)]:
    means={};metrics={};comparisons={}
    for setting,fs in settings.items():
        means[setting]={};metrics[setting]={};boot={}
        masks={'common16':common,'own_known':np.isin(np.arange(21),fs),'own_unseen':~np.isin(np.arange(21),fs),'normal':np.arange(21)==0}
        for method in ['erm','pls','pca']:
            cube=np.stack([cubes[f'{setting}_{method}_{seed}'] for seed in ids]);metrics[setting][method]={};means[setting][method]={};boot[method]={}
            for label,mask in masks.items():
                values=np.sqrt(cube[:,mask].mean((1,2)))
                metrics[setting][method][label]={'mean':float(values.mean()),'sd':float(values.std(ddof=1)),'per_seed':values.tolist()}
                means[setting][method][label]=float(values.mean())
                if label in ['common16','own_known']:boot[method][label]=np.sqrt(cube[:,mask].mean(1)[:,draws].mean(2)).mean(0)
        comparisons[setting]={}
        for ctrl in ['erm','pca']:
            a,b=means[setting]['pls'],means[setting][ctrl]
            gains=100*(1-np.array(metrics[setting]['pls']['common16']['per_seed'])/np.array(metrics[setting][ctrl]['common16']['per_seed']))
            comparisons[setting][ctrl]={'common16_gain_pct':100*(1-a['common16']/b['common16']),
                'own_known_cost_pct':100*(a['own_known']/b['own_known']-1),'per_seed_gain_pct':gains.tolist(),'positive_seed_count':int((gains>0).sum()),
                'common16_gain_ci95':np.quantile(100*(1-boot['pls']['common16']/boot[ctrl]['common16']),[.025,.975]).tolist(),
                'known_cost_ci95':np.quantile(100*(boot['pls']['own_known']/boot[ctrl]['own_known']-1),[.025,.975]).tolist(),
                'per_seed_known_cost_pct':(100*(np.array(metrics[setting]['pls']['own_known']['per_seed'])/np.array(metrics[setting][ctrl]['own_known']['per_seed'])-1)).tolist()}
    groups[group]={'seeds':ids,'means':means,'metrics':metrics,'comparisons':comparisons}
old=read(W/'source_composition_20260919/results.json')
for setting in settings:
    for method in ['erm','pls','pca']:
        for label,value in old['means'][setting][method].items():assert abs(groups['original3']['means'][setting][method][label]-value)<1e-12
    for ctrl in ['erm','pca']:
        for key in ['common16_gain_pct','own_known_cost_pct','common16_gain_ci95','known_cost_ci95']:
            np.testing.assert_allclose(groups['original3']['comparisons'][setting][ctrl][key],old['comparisons'][setting][ctrl][key],rtol=0,atol=1e-9)
frozen=read(O/'source_frozen.json');epoch=sum(r['epochs_run'] for s in frozen['settings'].values() for r in s['records'])
result={'complete':True,'settings':settings,'groups':groups,'new_fits':56,'new_epochs':epoch,'original3_reproduced':True,
    'units':'XMEAS35 original percentage points','bootstrap':'2000 paired Run draws RNG20260919, conditional on fixed trained models and fault set',
    'scope':'exposed221-230 source-composition sensitivity, all7 retained, not independent external process replication'}
(O/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
doc=['# 源组成实验七种子补齐结果\n','S0/S1/S2均采用相同七seed43–49。S0与原45–47结果复用，只新增S1/S2的43/44/48/49共56拟合。以下保留原3、新增4、合并7，不根据目标结果筛选种子。单位为XMEAS35原始成分百分点；共同未见集合16类，已见代价在各设置自身源工况上计算。\n']
for group,title in [('original3','原三个种子45–47'),('additional4','新增四个种子43/44/48/49'),('all7','完整七种子43–49')]:
    g=groups[group];rows=[];contrasts=[]
    for setting in settings:
        c=g['comparisons'][setting]['erm'];cp=g['comparisons'][setting]['pca'];mm=g['means'][setting]
        rows.append([setting]+[f"{mm[k]['common16']:.5f}" for k in ['erm','pls','pca']]+[f"{c['common16_gain_pct']:+.2f}",f"{c['own_known_cost_pct']:+.3f}"])
        for ctrl in ['erm','pca']:
            v=g['comparisons'][setting][ctrl];lo,hi=v['common16_gain_ci95']
            contrasts.append([setting,ctrl,f"{v['common16_gain_pct']:+.3f}",f'[{lo:+.3f}, {hi:+.3f}]',f"{v['positive_seed_count']}/{len(g['seeds'])}",', '.join(f'{x:+.3f}' for x in v['per_seed_gain_pct'])])
    doc+=['## '+title+'\n',table(['源设置','ERM RMSE','PLS RMSE','PCA RMSE','PLS对ERM收益/%','PLS已见代价/%'],rows),
        table(['源设置','PLS参照','未见收益/%','Run条件95%区间/%','正向seed数','按所列seed顺序逐seed收益/%'],contrasts)]
doc+=['## 新增源侧选择\n',table(['设置','seed','方法','所选λ','是否回退ERM'],
    [[name,c['seed'],c['kind'],c['strength'],'是' if c['strength']==0 else '否'] for name,s in frozen['settings'].items() for c in s['choices']]),
    f'\n新增拟合56，实际新增epoch为{epoch}，上限1680。原三seed的全部均值及条件区间复算一致。全部误差数组、预测和源选择单独保存，旧实验和Word不变。\n',
    '区间仅描述固定模型下的Run波动，不能以正区间覆盖单seed反例，也不能将三个设置当作三个独立过程。各方法使用同一信息边界与规则，但源组成变化会同时改变监督样本、预处理和方向估计。\n']
(O/'七种子结果与明细.md').write_text('\n'.join(doc),encoding='utf-8')
for name,c in groups['all7']['comparisons'].items():print(name,c,flush=True)
