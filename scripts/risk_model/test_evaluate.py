import unittest
import numpy as np
from .evaluate import coverage_tests,fz0,joint_tail_moment_test

class CalibrationTests(unittest.TestCase):
    def test_true_uniform_var_es_identification_moments(self):
        x=(np.arange(10000)+.5)/10000;v=np.full(len(x),.95);e=np.full(len(x),.975)
        r=joint_tail_moment_test(x,v,e,np.arange(len(x)),.95)
        self.assertAlmostEqual(r['VaR_identification_mean'],0,places=10)
        self.assertAlmostEqual(r['ES_identification_mean'],0,places=10)
    def test_zero_exceedances_is_reported_without_nan(self):
        r=coverage_tests(np.zeros(100,bool),np.arange(100),.95)
        self.assertEqual(r['exceedances'],0);self.assertTrue(np.isfinite(r['Kupiec_LR']))
        self.assertLess(r['Kupiec_pvalue'],.01)
    def test_independence_test_does_not_join_missing_dates(self):
        r=coverage_tests([False,True,True,False],[0,1,3,4],.95)
        self.assertEqual(r['transitions'],[0,1,1,0])
    def test_fz0_prefers_true_uniform_tail_to_biased_forecasts(self):
        x=(np.arange(100000)+.5)/100000
        true=fz0(x,np.full(len(x),.95),np.full(len(x),.975),.95).mean()
        wrong=fz0(x,np.full(len(x),.8),np.full(len(x),.85),.95).mean()
        self.assertLess(true,wrong)
        self.assertTrue(np.isnan(fz0([.5],[.2],[0.],.95)[0]))

if __name__=='__main__':unittest.main()
