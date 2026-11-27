import unittest
import numpy as np
import pandas as pd
from .core import one_day_and_gap_returns,causal_valuation,rolling_mean
from .samples import horizon_targets
from .splits import select_training,moments,normalize,context_union
from .financial import fundamental_values,financial_snapshots,FIELDS
from .accounting import mark_to_market,rebalance,convert_adjusted_units,UnresolvedHoldingError
from .dataset import validate_prior_predictions

class PreprocessingTests(unittest.TestCase):
    def test_gap_is_not_one_day_and_no_fake_zero(self):
        c=np.array([[10.],[np.nan],[np.nan],[12.],[11.]])
        r,g,k=one_day_and_gap_returns(c,np.isfinite(c))
        self.assertTrue(np.isnan(r[3,0]));self.assertEqual(k[3,0],3)
        self.assertAlmostEqual(g[3,0],np.log(1.2));self.assertAlmostEqual(r[4,0],np.log(11/12))

    def test_mark_carry_only_while_listed(self):
        c=np.array([[np.nan],[10.],[np.nan],[np.nan],[np.nan]])
        marks,age=causal_valuation(c,np.isfinite(c),np.array([[1],[1],[1],[0],[0]],bool))
        self.assertTrue(np.isnan(marks[0,0]));self.assertEqual(marks[2,0],10)
        self.assertEqual(age[2,0],1);self.assertTrue(np.isnan(marks[3,0]))

    def test_target_entry_and_exit_not_t_plus_h(self):
        c=np.arange(1,12,dtype=float)[:,None]
        p,s=horizon_targets(c,np.ones_like(c,bool),np.zeros(len(c)),5)
        self.assertAlmostEqual(float(s[0,0]),7/2-1)
        self.assertAlmostEqual(float(p[0,0,0]),np.log(7/2),places=6)
        self.assertEqual(float(p[0,0,2]),0)
        self.assertTrue(np.isnan(s[-1,0]))

    def test_horizon_vol_does_not_ignore_internal_suspension(self):
        c=np.arange(1,12,dtype=float)[:,None];c[3]=np.nan
        p,s=horizon_targets(c,np.isfinite(c),np.zeros(len(c)),5)
        self.assertTrue(np.isfinite(s[0,0]));self.assertTrue(np.isnan(p[0,0,1]))

    def test_future_perturbation_does_not_change_past_rolling(self):
        a=np.arange(20,dtype=float)[:,None];b=a.copy();b[12:]*=100
        np.testing.assert_allclose(rolling_mean(a,5)[:12],rolling_mean(b,5)[:12],equal_nan=True)

    def test_purge_unrealized_labels(self):
        f=pd.DataFrame({'decision_date':pd.to_datetime(['2019-11-29','2019-12-02']),
          'target_end_date':pd.to_datetime(['2019-12-31','2020-01-02']),'ok':[True,True]})
        self.assertEqual(select_training(f,'2012-01-01',pd.Timestamp('2019-12-31'),'ok').tolist(),[True,False])

    def test_scaler_tiny_unit_and_missing_mask(self):
        data=np.array([[1e-9,np.nan],[3e-9,2.]])
        s=moments([data[:1],data[1:]],['amihud','b'])
        z,m=normalize(data,s)
        np.testing.assert_allclose(z[:,0],[-1,1]);self.assertTrue(m[0,1]);self.assertEqual(z[0,1],0)

    def test_context_union_no_future_rows(self):
        f=pd.DataFrame({'origin_index':[3,7],'symbol_index':[0,0]})
        mask=context_union(f,(10,1),3)
        self.assertEqual(np.flatnonzero(mask[:,0]).tolist(),[1,2,3,5,6,7])

    def test_ttm_q1_uses_previous_full_year_minus_previous_q1(self):
        state={}
        q=2020*4
        def put(k,a,e,income,cash):
            state[k]={f:(v,k) for f,v in [('total_assets',a),('total_liabilities',a/2),('equity_parent_company',e),
              ('net_profit_parent_company',income),('cash_flow_from_operating_activities',cash)]}
        put(q,120,60,8,4);put(q-1,110,55,20,10);put(q-4,100,50,5,2)
        v,_,_=fundamental_values(state,q)
        self.assertAlmostEqual(v[1],23/55);self.assertAlmostEqual(v[2],12/110)

    def test_restatement_available_only_after_disclosure(self):
        rows=[]
        for sid,q,info,available,assets in [(0,'2019q4','2020-03-01','2020-03-02',100),
           (1,'2020q1','2020-04-20','2020-04-21',120),(2,'2019q4','2020-05-01','2020-05-04',110)]:
            d={f:np.nan for f in FIELDS};d.update(order_book_id='X',quarter=q,info_date=pd.Timestamp(info),
              available_from=pd.Timestamp(available),if_adjusted=0,rice_create_tm=sid,source_row_id=sid,
              total_assets=assets,total_liabilities=60)
            rows.append(d)
        a=financial_snapshots(pd.DataFrame(rows[:2]));b=financial_snapshots(pd.DataFrame(rows))
        pd.testing.assert_frame_equal(a,b.iloc[:2].reset_index(drop=True))
        self.assertEqual(int(b.iloc[-1].report_quarter_id),2020*4)
        self.assertAlmostEqual(float(b.iloc[1].debt_to_assets),.5)

    def test_cash_fees_and_locked_positions(self):
        result=rebalance([10,0],0,[10,10],[0,1],[True,True],[False,True])
        np.testing.assert_allclose(result['units'],[10,0]);self.assertEqual(result['fees'],0)
        result=rebalance([10,0],0,[10,10],[0,1],[True,True],[True,True])
        self.assertAlmostEqual(result['nav_before']-result['nav_after'],result['fees'])
        self.assertGreater(result['fees'],.199);self.assertGreaterEqual(result['cash'],0)

    def test_unresolved_terminal_raises(self):
        with self.assertRaises(UnresolvedHoldingError):mark_to_market([1],[np.nan])
        self.assertEqual(mark_to_market([0],[np.nan],10),10)

    def test_conversion_preserves_raw_share_units(self):
        self.assertAlmostEqual(convert_adjusted_units(2,3,4,1.6),2.4)

    def test_prior_provenance_rejects_in_sample_fit(self):
        d={'row_id':[1],'decision_date':['2020-01-02'],'S1_fit_cutoff':['2020-02-01'],
          'S1_latest_training_label_end':['2020-01-31']}
        d.update({f'P{j}':[0.] for j in range(16)})
        with self.assertRaises(ValueError):validate_prior_predictions(pd.DataFrame(d))

if __name__=='__main__':unittest.main()
