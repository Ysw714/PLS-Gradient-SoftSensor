# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
from common_pca import *
assert not (OUT/'protocol.json').exists()
norm=np.load(ROB/'normal_minmax.npz')
save('protocol.json',dict(seeds_train=[45,46,47],kinds=['pca'],strengths=[.1,1.,10.],
 question='Does supervised PLS span add value beyond unsupervised PCA span at same protected rank8?',
 status='Additional developmental mechanism control on previously scored target201-210; not another blind confirmation. No PLS/model retuning.',
 basis='PCA top8 eigenvectors of centered pooled source-fit last7x33 covariance in exact same fixed MinMax coordinates. No source/target y used to construct PCA.',
 selector='Identical baseline+one source Run SEM budget, minimize own PCA-complement energy/223, baseline included. Same checkpoints/strengths/seeds/initialization/training budget.',
 reuse='Reuse pipeline-confirm baseline and PLS/global/random results; fit only9 PCA candidates.',
 hashes={str(f):sha(f) for f in [DATA,ROB/'normal_minmax.npz',PRIOR/'training_complete.json',PRIOR/'source_selection.json',PRIOR/'predictions.npz']}))
with np.load(DATA) as d:x=((d['X_train'].astype('float32')-norm['x_low'])/norm['x_range'])[:,-7:,:].reshape(-1,231).astype(float)
x-=x.mean(0);cov=x.T@x/(len(x)-1);v,w=np.linalg.eigh(cov);q=w[:,-8:][:,::-1].copy()
np.testing.assert_allclose(q.T@q,np.eye(8),atol=1e-12)
np.savez(OUT/'basis.npz',pca=q.astype('float32'),explained_variance_ratio=v[-8:].sum()/v.sum())
s=(PRIOR/'train.py').read_text(encoding='utf-8').replace('from common_pipeline import *','from common_pca import *')
s=s.replace("[('baseline',0.)]+[(k,l) for k in p['kinds'] for l in p['strengths']]","[(k,l) for k in p['kinds'] for l in p['strengths']]")
s=s.replace("qs['global']=None","qs['global']=None;qs['pca']=torch.tensor(np.load(OUT/'basis.npz')['pca'])")
s=s.replace('total=10','total=3').replace('len(records)==10','len(records)==3').replace('new_fits=10','new_fits=3')
(OUT/'train.py').write_text(s,encoding='utf-8')
print('PCA protocol fixed, explained variance',v[-8:].sum()/v.sum())
