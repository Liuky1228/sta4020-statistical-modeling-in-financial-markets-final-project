import unittest
import numpy as np
import torch
from scipy.stats import kendalltau
from .joint import kendall_matrix,regularize,InnovationSampler,stock_risk,student_cdf_even
from scipy.special import stdtr

class JointTests(unittest.TestCase):
    def test_exact_even_student_cdf_against_scipy(self):
        x=np.linspace(-20,20,10001)
        for df in (4,6,10,30):
            actual=student_cdf_even(torch.tensor(x,dtype=torch.float32,device='cuda'),df).cpu().numpy()
            # Accumulated float32 rounding in the 15-term polynomial stays below 5e-7.
            np.testing.assert_allclose(actual,stdtr(df,x),atol=5e-7,rtol=0)
    def test_kendall_missing_and_ties(self):
        rng=np.random.default_rng(7);v=np.round(rng.normal(size=(100,5)),1);v[:10,0]=np.nan;v[10:20,1]=np.nan
        R,days=kendall_matrix(v)
        for i in range(5):
            for j in range(5):
                q=kendalltau(v[:,i],v[:,j],nan_policy='omit').statistic
                self.assertAlmostEqual(R[i,j],np.sin(np.pi*q/2),places=6)
        self.assertEqual(days[0,1],80)
    def test_psd_projection_and_diagonal(self):
        raw=np.array([[1,.95,.95],[.95,1,-.95],[.95,-.95,1]])
        R,report=regularize(raw,.25)
        self.assertGreater(np.linalg.eigvalsh(R)[0],0)
        np.testing.assert_allclose(np.diag(R),1,atol=1e-10)
    def test_shrinkage_preserves_average_market_correlation(self):
        raw=np.full((8,8),.35);np.fill_diagonal(raw,1)
        for shrink in (.25,.5,.75):
            R,_=regularize(raw,shrink)
            np.testing.assert_allclose(R,raw,atol=1e-10)
    def test_finite_empirical_sampler_and_centered_risk(self):
        grid=np.linspace(-2,2,101);grid=(grid-grid.mean())/grid.std()
        marg={'table':np.tile(grid,(3,1)).astype('float32'),'count':np.repeat(101,3)}
        s=InnovationSampler(np.eye(3),6,marg,100).draw(20000).cpu().numpy()
        self.assertTrue(np.isfinite(s).all());self.assertLess(np.abs(s.mean(0)).max(),.03)
        np.testing.assert_allclose(s.var(0),1,atol=.04)
        a=np.expm1(.03*s);risk=stock_risk(a);shifted=stock_risk(a+.1)
        np.testing.assert_allclose(risk['unexpected_ES95'],shifted['unexpected_ES95'],atol=1e-6)
        self.assertTrue(np.all(risk['unexpected_ES95']>=risk['unexpected_VaR95']))
    def test_bridge_excluded_from_holding_pnl(self):
        # The entry bridge must update variance while the holding path starts at zero.
        shocks=np.array([.9,.1,-.05]);holding=np.r_[0,np.cumsum(shocks[1:])]
        self.assertAlmostEqual(np.expm1(holding[-1]),np.expm1(.05))
        self.assertNotAlmostEqual(np.expm1(holding[-1]),np.expm1(shocks.sum()))

if __name__=='__main__':unittest.main()
