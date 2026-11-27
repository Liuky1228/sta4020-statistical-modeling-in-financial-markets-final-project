"""Self-financing adjusted-unit ledger, lagged trades and conversion entitlements."""
import numpy as np
from .core import *

class Book:
    def __init__(self,data,cost=None):
        self.d=data;self.units=np.zeros(data.N);self.cash=1.;self.pending=[];self.cost=cfg()['cost_one_way'] if cost is None else cost
        self.trades=[];self.event_log=[];self.remaps=[];self.exit_orders=set();self.total_cost=0.
        self.event_calendar={}
        for e in data.events:
            t=int(data.cal.searchsorted(pd.Timestamp(e['effective'])));self.event_calendar.setdefault(t,[]).append(e)
    def actions(self,t):
        d=self.d;self.remaps=[]
        for e in self.event_calendar.get(t,[]):
            old=d.ids[e['old']];new=d.ids[e['new']]
            if self.units[old]<=1e-15:continue
            last=int(d.last_quote[max(t-1,0),old])
            if last<0:raise ValueError('No predecessor quote for conversion')
            rawshares=self.units[old]*d.a('factor')[max(t-1,0),old]*e['ratio']
            carry=float(self.units[old]*d.a('valuation_adjusted_close')[max(t-1,0),old])
            unlock=int(d.cal.searchsorted(pd.Timestamp(e['unlock']))) if e['unlock'] else t
            external=bool(e.get('external_unquoted',False))
            self.pending.append({'old':old,'new':new,'rawshares':rawshares,'value':carry,'unlock':unlock,'effective':t,'last_quote':last,
              'external_unquoted':external,'external_label':e.get('external_label')})
            self.units[old]=0
            self.event_log.append({'date':d.cal[t],'event':'convert_to_entitlement','old':e['old'],'new':e.get('external_label',e['new']),
              'raw_shares':float(rawshares),'carried_value':carry,'source':e['source'],'fractional_share_assumption':True})
        keep=[]
        for e in self.pending:
            new=e['new']
            if not e['external_unquoted'] and d.a('observed')[t,new]:e['value']=float(e['rawshares']*d.a('raw_close')[t,new])
            if not e['external_unquoted'] and t>=e['unlock'] and d.a('observed')[t,new]:
                self.units[new]+=e['rawshares']/d.a('factor')[t,new];self.remaps.append((e['old'],new))
                self.event_log.append({'date':d.cal[t],'event':'entitlement_delivered','old':d.symbols[e['old']],
                  'new':d.symbols[new],'market_value':e['value'],'before_unlock_sale':False})
            else:keep.append(e)
        self.pending=keep
    def values(self,t):
        d=self.d;held=self.units>1e-15;price=np.asarray(d.a('valuation_adjusted_close')[t],float)
        bad=held&~np.isfinite(price)
        if bad.any():raise ValueError(f'Unresolved held terminal mark on {d.cal[t].date()}: {[d.symbols[i] for i in np.flatnonzero(bad)]}')
        v=np.where(held,self.units*np.where(np.isfinite(price),price,0),0)
        for e in self.pending:v[e['old']]+=e['value']
        return v
    def nav(self,t):return float(self.cash+self.values(t).sum())
    def weights(self,t):return self.values(t)/self.nav(t)
    def frozen(self,t):
        held=self.values(t)>1e-12;frozen=held&~self.d.a('can_sell')[t]
        for e in self.pending:frozen[e['old']]=True
        return frozen
    def sell(self,t,i,value,reason,decision):
        d=self.d;price=float(d.a('valuation_adjusted_close')[t,i]);available=self.units[i]*price
        amount=min(float(value),float(available))
        if amount<=1e-12:return 0.
        quantity=amount/price;self.units[i]=max(0,self.units[i]-quantity);fee=amount*self.cost;self.cash+=amount-fee;self.total_cost+=fee
        self.trades.append({'decision_date':d.cal[decision],'execution_date':d.cal[t],'symbol':d.symbols[i],'side':'sell',
          'adjusted_units':quantity,'price_adjusted':price,'notional':amount,'fee':fee,'reason':reason,
          'execution_can_trade':bool(d.a('can_sell')[t,i])});return amount
    def execute(self,t,target=None,decision=None,reason='scheduled'):
        d=self.d;turnover=0.;fees_before=self.total_cost;blocked_buy=0.;blocked_sell=0.
        # Persistent exits were decided at the previous close, never at this close.
        for i in sorted(self.exit_orders):
            if self.units[i]>1e-15 and d.a('can_sell')[t,i]:
                turnover+=self.sell(t,i,self.units[i]*d.a('valuation_adjusted_close')[t,i],'known_ineligible_exit',t-1)
        if target is not None:
            target=target.copy()
            for old,new in self.remaps:target[new]+=target[old];target[old]=0
            nav=self.nav(t);desired=target*nav
            # Entitlements are marked but cannot be sold before delivery.
            for e in self.pending:desired[e['old']]=e['value']
            actual=self.values(t)
            for i in np.flatnonzero((actual-desired)>1e-10):
                if self.units[i]>1e-15 and d.a('can_sell')[t,i]:turnover+=self.sell(t,i,actual[i]-desired[i],reason,decision)
                else:blocked_sell+=float(actual[i]-desired[i])
            actual=self.values(t);wanted=np.maximum(desired-actual,0)
            for i in np.flatnonzero(wanted>1e-10):
                if not d.a('can_buy')[t,i] or i in self.exit_orders:blocked_buy+=float(wanted[i]);wanted[i]=0
            total=float(wanted.sum());scale=min(1,max(self.cash,0)/(total*(1+self.cost))) if total>0 else 0
            for i in np.flatnonzero(wanted>1e-10):
                value=float(wanted[i]*scale)
                if value<=1e-12:continue
                price=float(d.a('valuation_adjusted_close')[t,i]);quantity=value/price;fee=value*self.cost
                self.units[i]+=quantity;self.cash-=value+fee;self.total_cost+=fee;turnover+=value
                self.trades.append({'decision_date':d.cal[decision],'execution_date':d.cal[t],'symbol':d.symbols[i],'side':'buy',
                  'adjusted_units':quantity,'price_adjusted':price,'notional':value,'fee':fee,'reason':reason,'execution_can_trade':True})
        if self.cash<-1e-9:raise AssertionError('Ledger borrowed cash')
        if abs(self.cash)<1e-12:self.cash=0.
        return {'executed_notional':turnover,'fees':self.total_cost-fees_before,'blocked_buy_notional':blocked_buy,'blocked_sell_notional':blocked_sell}
    def set_exits(self,t):
        d=self.d;held=self.units>1e-15
        bad=~d.a('membership')[t]|d.a('is_st')[t]
        self.exit_orders=set(int(i) for i in np.flatnonzero(held&bad))

