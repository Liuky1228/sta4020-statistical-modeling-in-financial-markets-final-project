import unittest
import numpy as np
from scipy.optimize._numdiff import approx_derivative
from .gjr import calculate

class GJRTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(42);self.y=rng.normal(size=(4,80));self.y[0,20:25]=np.nan
        self.x=rng.normal(size=(4,80,2))*.3;self.g=np.zeros((4,80),np.int16);self.g[2:]=1;self.g[0,50:]=1
        self.reset=np.zeros((4,80),bool);self.reset[1,30]=True;self.w=np.isfinite(self.y).astype(float);self.w[:,:10]=0;self.w/=self.w.sum()
        self.kappa=np.array([.35,.6]);self.p=np.array([.2,.1,3.,2.5,-3.,-2.7,-3.5,-3.2,.1,-.1])
    def test_full_analytic_gradient(self):
        def f(p):return calculate(p,self.y,self.x,self.g,self.reset,self.w,self.kappa,2,2)
        actual=f(self.p)[1];numeric=approx_derivative(lambda p:f(p)[0],self.p,method='3-point').ravel()
        np.testing.assert_allclose(actual,numeric,atol=2e-6,rtol=1e-4)
    def test_future_perturbation_cannot_change_past_states(self):
        h=calculate(self.p,self.y,self.x,self.g,self.reset,self.w,self.kappa,2,2,False)[2]
        y=self.y.copy();x=self.x.copy();y[:,50:]*=50;x[:,50:]*=20
        after=calculate(self.p,y,x,self.g,self.reset,self.w,self.kappa,2,2,False)[2]
        np.testing.assert_allclose(h[:,:50],after[:,:50]);self.assertTrue((h>0).all())
    def test_negative_news_increases_variance_more(self):
        y=np.array([[2.,0.],[-2.,0.]]);x=np.empty((2,2,0));g=np.zeros((2,2),np.int16);reset=np.zeros((2,2),bool);w=np.zeros((2,2))
        p=np.array([0.,3.,-3.,-3.]);h=calculate(p,y,x,g,reset,w,np.array([.5]),1,0,False)[2]
        self.assertGreater(h[1,1],h[0,1])

if __name__=='__main__':unittest.main()
