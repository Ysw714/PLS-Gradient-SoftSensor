# HISTORICAL AUDIT SOURCE: not a standalone execution entry. See README.
from common import *
from sklearn.preprocessing import StandardScaler

def main():
    protocol=read(O/'protocol.json');checks=[]
    with np.load(O/'training_rows.npz') as raw:
        for name,fs in SETS.items():
            folder=O/name
            ix=np.isin(raw['fault'],fs)&(raw['run']<=25)
            sx=StandardScaler().fit(raw['x'][ix].reshape(-1,33));sy=StandardScaler().fit(raw['y'][ix].reshape(-1,1))
            with np.load(folder/'transforms.npz') as tr,np.load(folder/'source_data.npz') as d:
                np.testing.assert_array_equal(sx.mean_,tr['x_mean']);np.testing.assert_array_equal(sx.scale_,tr['x_scale'])
                np.testing.assert_array_equal(sy.mean_,tr['y_mean']);np.testing.assert_array_equal(sy.scale_,tr['y_scale'])
                assert set(np.unique(d['fit_run']))==set(range(1,26)) and set(np.unique(d['val_run']))==set(range(26,33))
                assert not set(d['fit_run'])&set(d['val_run'])
                for split in ['fit','val']:
                    for group,f in enumerate(fs):
                        for rid in [int(d[split+'_run'].min()),int(d[split+'_run'].max())]:
                            ri=np.flatnonzero((raw['fault']==f)&(raw['run']==rid))[0]
                            xstd=((raw['x'][ri]-tr['x_mean'])/tr['x_scale']).astype('float32')
                            ystd=((raw['y'][ri]-tr['y_mean'][0])/tr['y_scale'][0]).astype('float32')
                            mask=(d[split+'_group']==group)&(d[split+'_run']==rid)
                            for j in [0,234,468]:
                                np.testing.assert_array_equal(d[split+'_x'][mask][j],(xstd[j:j+32]-tr['x_low'])/tr['x_span'])
                                expected_y=(ystd[31:]-float(tr['y_low']))/float(tr['y_span'])
                                assert d[split+'_y'][mask][j]==expected_y[j]
                                checks.append((name,split,group,rid,j))
                # Normal input and supervised endpoint ranges must match the legacy rule.
                nr=raw['x'][(raw['fault']==0)&(raw['run']<=25)]
                ns=((nr-tr['x_mean'])/tr['x_scale']).astype('float32')
                np.testing.assert_array_equal(ns.min((0,1)),tr['x_low'])
                ny=((raw['y'][(raw['fault']==0)&(raw['run']<=25),31:]-tr['y_mean'][0])/tr['y_scale'][0]).astype('float32')
                assert ny.min()==tr['y_low'] and np.ptp(ny)==tr['y_span']
                q=tr['pls'];pca=tr['pca'];assert q.shape==pca.shape==(231,8)
                for q0 in [q,pca]:np.testing.assert_allclose(q0.T@q0,np.eye(8),atol=1e-6)
                m=model(45);z=torch.tensor(d['fit_x'][:5],requires_grad=True)
                g=torch.autograd.grad(m(z).sum(),z,create_graph=True)[0];assert g[:,:-7].abs().max()==0
                energy(m,z,torch.tensor(q),True).mean().backward()
                assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
    save(O/'preparation_verification.json',{'passed':True,'independent_raw_window_checks':len(checks),'train_val_run_disjoint':True,
        'scaling_source_only_and_legacy_order_verified':True,'normal_target_endpoint_range_verified':True,'basis_orthogonality':True,'second_derivative_finite':True})
    print('PREPARATION VERIFIED',len(checks))

if __name__=='__main__':main()
