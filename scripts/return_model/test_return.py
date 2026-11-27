import unittest
import numpy as np
import pandas as pd
import torch
from .common import cfg,prior16,train_mask
from .s1 import ridge_fit
from .network import Representation

class ReturnTests(unittest.TestCase):
    def test_ridge_matches_augmented_least_squares_and_residuals(self):
        rng=np.random.default_rng(4);x=rng.normal(size=(200,5));y=x@rng.normal(size=(5,3))+2+rng.normal(size=(200,3))*.1
        beta,s,n=ridge_fit([(x[:80],y[:80]),(x[80:],y[80:])],20)
        a=np.column_stack([x,np.ones(len(x))]);reg=np.diag([np.sqrt(20)]*5+[0])
        reference=np.linalg.lstsq(np.vstack([a,reg]),np.vstack([y,np.zeros((6,3))]),rcond=None)[0]
        np.testing.assert_allclose(beta,reference,atol=1e-12)
        np.testing.assert_allclose(s,(y-a@beta).std(0),atol=1e-12)

    def test_priors_consistent_outer_coordinates(self):
        raw=np.ones((2,8))*2;res={'2012':[.5]*8,'2013':[1.]*8};norm={'mean':[1.]*8,'std':[2.]*8}
        p=prior16(raw,[2012,2013],res,norm)
        np.testing.assert_allclose(p[:,:8],.5);np.testing.assert_allclose(p[0,8:],np.log(.25))
        np.testing.assert_allclose(p[1,8:],np.log(.5))

    def test_training_boundary_purges_unrealized_labels(self):
        f=pd.DataFrame({'decision_date':pd.to_datetime(['2019-11-29','2019-12-02']),
          'target_end_date':pd.to_datetime(['2019-12-31','2020-01-02']),'S2_label_valid':[True,True]})
        self.assertEqual(train_mask(f,2020,'S2').tolist(),[True,False])

    def test_gradient_routing_and_inference_shape(self):
        torch.set_num_threads(2);torch.manual_seed(1);c=cfg();c['layers']=1
        m=Representation(c);x=torch.randn(3,126,40);mask=torch.zeros_like(x,dtype=torch.bool)
        future=torch.randn(3,21,40);fm=torch.zeros_like(future,dtype=torch.bool);p=torch.randn(3,16)
        m.eval();la,lr=m.losses(x,mask,p,future,fm,False)
        la.backward();self.assertTrue(any(q.grad is not None for q in m.anchor.parameters()))
        self.assertTrue(all(q.grad is None for q in m.encoder.parameters()))
        m.zero_grad(set_to_none=True);la,lr=m.losses(x,mask,p,future,fm,False);lr.backward()
        self.assertTrue(all(q.grad is None for q in m.anchor.parameters()))
        self.assertTrue(any(q.grad is not None for q in m.encoder.parameters()))
        self.assertTrue(all(q.grad is None for q in m.teacher.parameters()))
        self.assertTrue(all(q.grad is None for q in m.stable_anchor.parameters()))
        with torch.no_grad():
            before=m.descriptors(x,mask,p).clone()
            m.losses(x,mask,p,future*100,fm,False)
            after=m.descriptors(x,mask,p)
        self.assertEqual(tuple(before.shape),(3,312));torch.testing.assert_close(before,after)

    def test_ema_is_parameter_average(self):
        c=cfg();c['layers']=1;m=Representation(c)
        a=next(m.teacher.parameters());b=next(m.encoder.parameters());before=a.clone()
        with torch.no_grad():b.add_(1)
        m.ema();torch.testing.assert_close(a,before*c['target_EMA']+b*(1-c['target_EMA']))

if __name__=='__main__':unittest.main()
