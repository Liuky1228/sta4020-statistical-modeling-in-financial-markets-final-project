import unittest
import numpy as np
from scipy.optimize._numdiff import approx_derivative
from .marginal import likelihood_gradient,filter_variance
from .common import loss_tail

class RiskTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(5130);self.y=rng.normal(size=(4,70));self.y[0,15:18]=np.nan
        self.x=rng.normal(size=(4,70,3))*.2;self.g=np.zeros((4,70),np.int16);self.g[2:]=1;self.g[0,35:]=1
        self.reset=np.zeros((4,70),bool);self.reset[3,20]=True
        self.weight=np.isfinite(self.y).astype(float);self.weight[:,:10]=0;self.weight/=self.weight.sum()
        self.param=np.array([.1,.2,3.3,2.5,-2.2,-1.8,.1,-.1,.05])
    def test_adjoint_gradient_with_missing_and_industry_change(self):
        def fun(p):return likelihood_gradient(p,self.y,self.x,self.g,self.reset,self.weight,2,3,.995)
        _,g=fun(self.param);numeric=approx_derivative(lambda p:fun(p)[0],self.param,method='3-point').ravel()
        np.testing.assert_allclose(g,numeric,atol=2e-6,rtol=1e-4)
    def test_future_data_does_not_change_past_variance(self):
        before=filter_variance(self.param,self.y,self.x,self.g,self.reset,2,3,.995)
        y=self.y.copy();x=self.x.copy();y[:,45:]*=100;x[:,45:]*=5
        after=filter_variance(self.param,y,x,self.g,self.reset,2,3,.995)
        np.testing.assert_allclose(before[:,:45],after[:,:45])
        self.assertTrue(np.isfinite(before).all());self.assertTrue((before>0).all())
    def test_missing_observation_uses_expected_shock_not_zero(self):
        y=np.array([[1.,np.nan,2.]]);x=np.empty((1,3,0));g=np.zeros((1,3),np.int16);reset=np.zeros((1,3),bool)
        p=np.array([0.,3.,-2.]);h=filter_variance(p,y,x,g,reset,1,0,.995)
        persistence=.995/(1+np.exp(-3.))
        self.assertAlmostEqual(h[0,2],1-persistence+persistence*h[0,1])
    def test_fractional_cvar_is_not_conditional_mean_at_discrete_ties(self):
        v,e=loss_tail([0,0,0,1],.5)
        self.assertEqual(v,0);self.assertAlmostEqual(e,.5)

if __name__=='__main__':unittest.main()
