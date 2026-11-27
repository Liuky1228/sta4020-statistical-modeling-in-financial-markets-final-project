"""Research ledger primitives. Adjusted units already embed cash distributions/splits."""
import numpy as np

class UnresolvedHoldingError(RuntimeError):
    pass

def mark_to_market(units,prices,cash=0):
    units=np.asarray(units,float);prices=np.asarray(prices,float)
    held=units>1e-12
    if np.any(held&(~np.isfinite(prices)|(prices<=0))):
        raise UnresolvedHoldingError('Held security has no valid mark: resolve terminal conversion/payout; never liquidate at zero or silently carry past delisting.')
    return float(cash+np.sum(units[held]*prices[held]))

def rebalance(units,cash,prices,target_weights,can_buy,can_sell,cost=.001):
    """Execute at observed next-session close; blocked orders remain held/cash.

    Fractional adjusted units, no leverage, fees on executed buy AND sell notional.
    Orders must come from a prior decision. Masks describe actual execution-day feasibility.
    """
    units=np.asarray(units,float).copy();p=np.asarray(prices,float);w=np.asarray(target_weights,float)
    if np.any(units<0) or cash<-1e-8 or np.any(w<0) or not np.isclose(w.sum(),1):raise ValueError('Long-only fully allocated target required')
    if not 0<=cost<1:raise ValueError('Invalid transaction cost')
    nav=mark_to_market(units,p,cash)
    finite=np.isfinite(p)&(p>0)
    current=np.where(units>0,units*np.where(finite,p,0),0)
    delta=w*nav-current
    sales=np.where(np.asarray(can_sell,bool)&finite,np.maximum(-delta,0),0)
    sold_units=np.divide(sales,p,out=np.zeros_like(sales),where=finite)
    units-=sold_units;cash+=sales.sum()*(1-cost)
    desired=np.where(np.asarray(can_buy,bool)&finite,np.maximum(delta,0),0)
    budget=max(cash,0)/(1+cost)
    buys=desired*min(1,budget/desired.sum()) if desired.sum()>0 else desired
    units+=np.divide(buys,p,out=np.zeros_like(buys),where=finite)
    cash-=buys.sum()*(1+cost)
    fees=float((sales.sum()+buys.sum())*cost)
    return {'units':units,'cash':float(max(cash,0)),'fees':fees,'buy_notional':float(buys.sum()),
      'sell_notional':float(sales.sum()),'nav_before':nav,'nav_after':mark_to_market(units,p,max(cash,0))}

def convert_adjusted_units(old_units,old_factor,new_factor,new_raw_shares_per_old):
    if min(old_factor,new_factor,new_raw_shares_per_old)<=0:raise ValueError('Positive factors and conversion ratio required')
    return old_units*old_factor*new_raw_shares_per_old/new_factor
