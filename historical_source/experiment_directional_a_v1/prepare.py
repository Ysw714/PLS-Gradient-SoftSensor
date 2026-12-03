# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
from common_a import *
from sklearn.cross_decomposition import PLSRegression
from threadpoolctl import threadpool_limits
if (OUT/'basis_result.json').exists():raise SystemExit('Basis already selected; do not repeat.')
norm=np.load(ROB/'normal_minmax.npz');lo=norm['x_low'];span=norm['x_range'];yl=float(norm['y_low']);ys=float(norm['y_range'])
with np.load(DATA) as d:
    x=((d['X_train'].astype('float32')-lo)/span)[:,-7:,:].reshape(-1,231).astype(float)
    y=(d['Y_train'].astype('float32').ravel()-yl)/ys
    v=((d['X_val'].astype('float32')-lo)/span)[:,-7:,:].reshape(-1,231).astype(float)
    vy=(d['Y_val'].astype('float32').ravel()-yl)/ys
records=[];models=[]
with threadpool_limits(limits=2):
    for rank in [1,2,4,8]:
        model=PLSRegression(n_components=rank,scale=False,max_iter=500,tol=1e-8)
        model.fit(x,y);pred=model.predict(v).ravel();score=base.mse(pred,vy)
        records.append(dict(rank=rank,source_val_mse=score));models.append(model)
        print('PLS',rank,score,flush=True)
winner=int(np.argmin([r['source_val_mse'] for r in records]));rank=records[winner]['rank'];model=models[winner]
q=np.linalg.qr(model.x_rotations_)[0][:,:rank]
qr=np.linalg.qr(np.random.default_rng(20260914).standard_normal((231,rank)))[0]
np.testing.assert_allclose(q.T@q,np.eye(rank),atol=1e-12);np.testing.assert_allclose(qr.T@qr,np.eye(rank),atol=1e-12)
np.savez(OUT/'basis.npz',quality=q.astype('float32'),random=qr.astype('float32'),x_rotations=model.x_rotations_,coef=model.coef_)
save('basis_result.json',dict(ranks=records,chosen_rank=rank,dimension=231,
    definition='Orthonormal span of PLS x_rotations in last7x33 normal-minmax input coordinates; TCN receptive field7.',
    selection='Minimum source validation regression MSE, no target-domain inputs or labels.',
    not_causal='Predictive linear source subspace only; not proof of quality invariance or causal directions.',
    hashes={str(DATA):sha(DATA),str(ROB/'normal_minmax.npz'):sha(ROB/'normal_minmax.npz')},basis_sha256=sha(OUT/'basis.npz')))
