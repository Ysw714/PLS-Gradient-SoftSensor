# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
from common import *
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression
from threadpoolctl import threadpool_limits

def main():
    assert not (O/'protocol.json').exists(),'No automatic rerun'
    extract=read(O/'extraction.json');assert sha(O/'training_rows.npz')==extract['output_sha256']
    files=[O/'协议.md',O/'common.py',O/'prepare.py',O/'train.py',O/'training_rows.npz',O/'extract_sources.py',
        W/'final_erm_221_230_v1/predictions.npz',W/'final_erm_221_230_v1/rows.npz',W/'final_erm_221_230_v1/acquisition.json',
        W/'experiment_unseen33_v1/scalers.npz',W/'experiment_backbone_fit_v1/backbones.py',W/'experiment_robust_tcn_v1/objectives.py']
    files += [Path(r['checkpoint']) for r in read(W/'final_erm_221_230_v1/acquisition.json')['models']]
    hashes={str(p):sha(p) for p in files}
    configs=[('erm',0.)]+[(kind,l) for kind in ['pls','pca'] for l in [.1,1.,10.]]
    orders={}
    for name in SETS:
        orders[name]=[(seed,*configs[i]) for seed in [45,46,47] for i in np.random.default_rng(20260919+seed).permutation(7)]
    save(O/'protocol.json',{'sets':SETS,'seeds':[45,46,47],'orders':orders,'new_fits':42,'max_epochs':30,'patience':10,
        'seconds_per_setting':7200,'hashes':hashes,'runtime':{'torch':torch.__version__,'numpy':np.__version__,'threads_per_process':2,'device':'cpu'},
        'primary_target_faults':[f for f in range(1,21) if f not in [1,2,10,11]],'target_runs':list(range(221,231)),
        'evaluation_units':'raw recorded XMEAS35 percentage points, inverse old scaler for S0 cache only','test_identity':'exposed development sensitivity, no new blind data'})
    with np.load(O/'training_rows.npz') as d:raw=d['x'];labels=d['y'];fault=d['fault'];run=d['run']
    summary={}
    for name,fs in SETS.items():
        folder=O/name;folder.mkdir()
        fit=np.isin(fault,fs)&(run<=25)
        sx=StandardScaler().fit(raw[fit].reshape(-1,33));sy=StandardScaler().fit(labels[fit].reshape(-1,1))
        normal=raw[(fault==0)&(run<=25)]
        ns=((normal-sx.mean_)/sx.scale_).astype('float32')
        low=ns.min((0,1));span=np.ptp(ns,axis=(0,1));span[span==0]=1
        ny=((labels[(fault==0)&(run<=25)]-sy.mean_[0])/sy.scale_[0]).astype('float32')
        yl=float(ny.min());ys=float(np.ptp(ny));assert ys>0
        pack={}
        for split,runs in [('fit',range(1,26)),('val',range(26,33))]:
            xx=[];yy=[];gg=[];rr=[]
            for group,f in enumerate(fs):
                for rid in runs:
                    ids=np.flatnonzero((fault==f)&(run==rid));assert len(ids)==1;i=ids[0]
                    standardized=((raw[i]-sx.mean_)/sx.scale_).astype('float32')
                    yy_std=((labels[i]-sy.mean_[0])/sy.scale_[0]).astype('float32')
                    win=np.lib.stride_tricks.sliding_window_view(standardized,32,axis=0).transpose(0,2,1).copy()
                    xx.append((win-low)/span);yy.append((yy_std[31:]-yl)/ys)
                    gg.append(np.full(469,group));rr.append(np.full(469,rid))
            pack.update({split+'_x':np.concatenate(xx),split+'_y':np.concatenate(yy),split+'_group':np.concatenate(gg),split+'_run':np.concatenate(rr)})
        assert pack['fit_x'].shape==(35175,32,33) and pack['val_x'].shape==(9849,32,33)
        x=pack['fit_x'][:,-7:].reshape(-1,231).astype(float);v=pack['val_x'][:,-7:].reshape(-1,231).astype(float)
        ranks=[];models=[]
        with threadpool_limits(limits=2):
            for rank in [1,2,4,8]:
                m=PLSRegression(n_components=rank,scale=False,max_iter=500,tol=1e-8).fit(x,pack['fit_y'].astype(float))
                ranks.append({'rank':rank,'source_mse':mse(m.predict(v).ravel(),pack['val_y'])});models.append(m)
            best=int(np.argmin([r['source_mse'] for r in ranks]));rank=ranks[best]['rank']
            q=np.linalg.qr(models[best].x_rotations_)[0][:,:rank].astype('float32')
            centered=x-x.mean(0);eigenvalues,eigenvectors=np.linalg.eigh(centered.T@centered/(len(x)-1));pca=eigenvectors[:,-rank:].astype('float32')
        for basis in [q,pca]:np.testing.assert_allclose(basis.T@basis,np.eye(rank),atol=1e-6)
        np.savez_compressed(folder/'source_data.npz',**pack)
        np.savez(folder/'transforms.npz',x_mean=sx.mean_,x_scale=sx.scale_,y_mean=sy.mean_,y_scale=sy.scale_,x_low=low,x_span=span,y_low=yl,y_span=ys,pls=q,pca=pca)
        summary[name]={'faults':fs,'rank':rank,'rank_selection':ranks,'source_samples':[35175,9849],
            'source_data_sha256':sha(folder/'source_data.npz'),'transforms_sha256':sha(folder/'transforms.npz')}
        save(folder/'prepared.json',summary[name]);log(folder,'PREPARED',rank,ranks)
    save(O/'prepared.json',summary)

if __name__=='__main__':main()
