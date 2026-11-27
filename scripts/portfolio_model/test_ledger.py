import unittest
import numpy as np
import pandas as pd
from .ledger import Book
from .optimizer import es_gradient

class FakeData:
    def __init__(self):
        self.cal=pd.bdate_range('2020-01-02',periods=6);self.N=2;self.symbols=['OLD','NEW'];self.ids={'OLD':0,'NEW':1}
        raw=np.array([[10,30],[11,30],[np.nan,30],[np.nan,35],[np.nan,40],[np.nan,41]],float);factor=np.tile([2,5],(6,1))
        self.arr={'raw_close':raw,'factor':factor,'valuation_adjusted_close':raw*factor,'observed':np.isfinite(raw),
          'can_buy':np.isfinite(raw),'can_sell':np.isfinite(raw),'membership':np.ones((6,2),bool),'is_st':np.zeros((6,2),bool)}
        self.events=[{'old':'OLD','new':'NEW','effective':str(self.cal[2].date()),'unlock':str(self.cal[4].date()),'ratio':.5,'source':'fixture'}]
        self.last_quote=np.maximum.accumulate(np.where(np.isfinite(raw),np.arange(6)[:,None],-1),axis=0)
    def a(self,name):return self.arr[name]

class LedgerTests(unittest.TestCase):
    def test_fee_self_financing(self):
        d=FakeData();d.events=[];book=Book(d,.001);book.execute(1,np.array([1.,0.]),decision=0)
        self.assertAlmostEqual(book.cash,0);self.assertAlmostEqual(book.nav(1)+book.total_cost,1.)
        self.assertAlmostEqual(book.weights(1).sum(),1.)
    def test_blocked_buy_keeps_cash(self):
        d=FakeData();d.arr['can_buy'][1,0]=False;book=Book(d,.001);result=book.execute(1,np.array([1.,0.]),decision=0)
        self.assertAlmostEqual(book.cash,1);self.assertEqual(len(book.trades),0);self.assertGreater(result['blocked_buy_notional'],0)
    def test_conversion_quantity_and_unlock(self):
        d=FakeData();book=Book(d,0);book.units[0]=.02;book.cash=.56
        self.assertAlmostEqual(book.nav(1),1.)
        book.actions(2);self.assertEqual(book.units[0],0);self.assertEqual(len(book.pending),1)
        self.assertAlmostEqual(book.nav(2),1.16);self.assertEqual(book.units[1],0)
        book.actions(3);self.assertEqual(book.units[1],0);self.assertAlmostEqual(book.nav(3),1.26)
        book.actions(4);self.assertEqual(len(book.pending),0);self.assertAlmostEqual(book.units[1],.004);self.assertAlmostEqual(book.nav(4),1.36)
    def test_unresolved_terminal_fails_closed(self):
        d=FakeData();d.events=[];book=Book(d,0);book.units[0]=.02
        with self.assertRaises(ValueError):book.values(2)
    def test_known_unquoted_successor_retains_rights_not_cash(self):
        d=FakeData();d.events[0].update(new='OLD',external_label='OTC',external_unquoted=True)
        book=Book(d,0);book.units[0]=.02;book.cash=.56;book.actions(2)
        self.assertAlmostEqual(book.cash,.56);self.assertAlmostEqual(book.nav(2),1.)
        self.assertEqual(book.units[0],0);self.assertEqual(len(book.pending),1)
        book.actions(4);self.assertAlmostEqual(book.nav(4),1.);self.assertEqual(len(book.pending),1)
    def test_blocked_sell_keeps_position(self):
        d=FakeData();d.events=[];d.arr['can_sell'][1,0]=False;book=Book(d,0);book.units[0]=.05
        result=book.execute(1,np.array([0.,1.]),decision=0)
        self.assertAlmostEqual(book.units[0],.05);self.assertGreater(result['blocked_sell_notional'],0)
    def test_ES_gradient(self):
        rng=np.random.default_rng(7);R=rng.normal(size=(500,4))*.03;w=np.array([.1,.2,.3,.4]);value,gradient=es_gradient(R,w)
        numeric=[]
        for j in range(4):
            dx=np.zeros(4);dx[j]=1e-6;numeric.append((es_gradient(R,w+dx)[0]-es_gradient(R,w-dx)[0])/2e-6)
        np.testing.assert_allclose(gradient,numeric,atol=1e-7)

if __name__=='__main__':unittest.main()
