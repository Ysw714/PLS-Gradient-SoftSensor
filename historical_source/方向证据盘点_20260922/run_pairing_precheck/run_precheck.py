# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
"""Three source-only, within-background whole-Run label derangements."""
from pathlib import Path
import hashlib
import json
import time
import warnings
import numpy as np
import sklearn
from sklearn.cross_decomposition import PLSRegression
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

O=Path(__file__).resolve().parent
W=O.parents[1]
DATA=Path('<LOCAL_PATH>')
paths=[DATA,W/'experiment_robust_tcn_v1/normal_minmax.npz',W/'experiment_directional_a_v1/basis.npz',W/'experiment_directional_a_v1/basis_result.json']
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def save(name,d):
    (O/name).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
assert not (O/'protocol.json').exists(), 'Existing run: inspect saved results, do not repeat.'
hashes={str(p):sha(p) for p in paths}
prior=json.loads(paths[3].read_text(encoding='utf-8'))
assert hashes[str(DATA)]==prior['hashes'][str(DATA)]
assert hashes[str(paths[2])]==prior['basis_sha256']
save('protocol.json',{'seeds':[2026092201,2026092202,2026092203], 'rank':8,'new_PLS_fits':3,'new_TCN_fits':0,'source_train_runs':list(range(1,26)),'source_val_runs':list(range(26,33)),'source_groups':[0,1,10],'permutation':'uniform rejection sampled fixed-point-free permutation of 25 whole label Runs independently within each group; same time indices retained','no_target_arrays_accessed':True,'geometry_warning_overlap':0.95,'no_resampling_based_on_geometry_or_performance':True,'source_hashes':hashes,'numpy':np.__version__,'sklearn':sklearn.__version__})
norm=np.load(paths[1]);lo=norm['x_low'];span=norm['x_range'];yl=float(norm['y_low']);ys=float(norm['y_range'])
with np.load(DATA) as z:
    raw=z['X_train'].astype('float32');y=(z['Y_train'].astype('float32').ravel()-yl)/ys
    groups=z['M_train'].astype(int)
    assert raw.shape==(35175,32,33) and np.array_equal(groups,np.repeat([0,1,2],11725))
    # Establish temporal row ordering within all 75 Runs, independently of labels.
    windows=raw.reshape(3,25,469,32,33)
    assert np.array_equal(windows[:,:,:-1,1:,:],windows[:,:,1:,:-1,:])
    x=((raw-lo)/span)[:,-7:,:].reshape(-1,231).astype(float)
    del raw,windows
    v=((z['X_val'].astype('float32')-lo)/span)[:,-7:,:].reshape(-1,231).astype(float)
    vy=(z['Y_val'].astype('float32').ravel()-yl)/ys
    assert v.shape==(9849,231) and np.array_equal(z['M_val'],np.repeat([0,1,2],3283))
with np.load(paths[2]) as d:
    qreal=np.linalg.qr(d['x_rotations'])[0][:,:8]
    np.testing.assert_allclose(qreal,d['quality'],atol=1e-7,rtol=1e-6)
    coef=d['coef'].ravel().copy()
xmean=x.mean(0);ymean=float(y.astype(float).mean())
real_pred=(v-xmean)@coef+ymean
real_mse=float(np.mean((real_pred-vy.astype(float))**2))
expected=next(r['source_val_mse'] for r in prior['ranks'] if r['rank']==8)
assert abs(real_mse-expected)<1e-9,(real_mse,expected)
labels=y.reshape(3,25,469);rows=[];start=time.perf_counter()
with threadpool_limits(limits=2):
    for seed in [2026092201,2026092202,2026092203]:
        rng=np.random.default_rng(seed);perms=[];draw_counts=[]
        for group in range(3):
            n=0
            while True:
                perm=rng.permutation(25);n+=1
                if np.all(perm!=np.arange(25)):break
            perms.append(perm);draw_counts.append(n)
        wrong=np.stack([labels[g,perm,:] for g,perm in enumerate(perms)])
        for g,perm in enumerate(perms):
            assert np.array_equal(np.sort(wrong[g].ravel()),np.sort(labels[g].ravel()))
            assert np.array_equal(wrong[g],labels[g,perm])
            assert set(perm.tolist())==set(range(25)) and np.all(perm!=np.arange(25))
        np.savez_compressed(O/f'pairing_{seed}.npz',donor_run=np.array(perms)+1,recipient_run=np.arange(1,26),group_fault=np.array([0,1,10]))
        with warnings.catch_warnings():
            warnings.simplefilter('error',ConvergenceWarning)
            model=PLSRegression(n_components=8,scale=False,max_iter=500,tol=1e-8).fit(x,wrong.ravel())
        assert np.linalg.matrix_rank(model.x_rotations_)==8
        q=np.linalg.qr(model.x_rotations_)[0][:,:8]
        np.testing.assert_allclose(q.T@q,np.eye(8),atol=1e-10)
        singular=np.linalg.svd(qreal.T@q,compute_uv=False)
        overlap=float(np.mean(singular**2));angles=np.degrees(np.arccos(np.clip(singular,0,1)))
        frob=float(np.sum((qreal@qreal.T-q@q.T)**2))
        assert abs(frob-16*(1-overlap))<1e-10
        pred=model.predict(v).ravel();mse=float(np.mean((pred-vy.astype(float))**2))
        coef_null=model.coef_.ravel()
        coef_cos=float(coef@coef_null/(np.linalg.norm(coef)*np.linalg.norm(coef_null)))
        row={'seed':seed,'overlap':overlap,'principal_angles_deg':angles.tolist(),'projection_frobenius_distance':frob**.5,'true_label_validation_mse':mse,'true_label_validation_rmse_minmax':mse**.5,'validation_rmse_increase_pct':100*((mse/real_mse)**.5-1),'coefficient_cosine':coef_cos,'original_vs_wrong_label_correlation':float(np.corrcoef(y,wrong.ravel())[0,1]),'derangement_draw_counts':draw_counts,'n_iter':model.n_iter_,'near_overlap_warning':overlap>=.95}
        rows.append(row)
        np.savez_compressed(O/f'basis_{seed}.npz',q=q,q_float32=q.astype('float32'),coef=model.coef_,x_mean=model._x_mean,y_mean=model._y_mean,source_validation_prediction=pred)
        save('partial_results.json',rows)
        print(json.dumps(row,ensure_ascii=True),flush=True)
assert hashes=={str(p):sha(p) for p in paths}
save('results.json',{'complete':True,'reference_validation_mse':real_mse,'reference_validation_rmse_minmax':real_mse**.5,'rows':rows,'all_near_identical':all(r['near_overlap_warning'] for r in rows),'source_hashes_unchanged':True,'train_temporal_window_order_verified':True,'whole_label_run_and_group_marginals_preserved':True,'reference_prediction_matches_saved_score':True,'projection_geometry_identity_verified':True,'new_PLS_fits':3,'new_TCN_fits':0,'target_arrays_accessed':False,'seconds':time.perf_counter()-start,'scope':'Source-only geometric and linear prediction diagnostics; no neural or target performance conclusion.'})
