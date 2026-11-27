"""Replot frozen project results as an English / Times New Roman report atlas."""
import os,json,hashlib,shutil,html,argparse
from pathlib import Path
import numpy as np
import pandas as pd
from figure_style import apply_style,save_figure,polish,LABELS,COLORS,STYLES,AUDITS
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import FancyBboxPatch

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/figure_atlas_20261110'
MODELS=['Equal_weight','Alpha_only','GARCH','GARCH_X','GJR','GJR_X']
METHODS=['STOCK_JEPA','linear_Ridge','historical_mean']
PANELS=['development_2018_2019','primary_OOS_2020_2025','confirmation_2026']
PANEL_NAMES=['Development: 2018-2019','Primary test: 2020-2025','2026 confirmation']
SOURCES={};ACTIVE=set();RECORDS=[];CACHE={}

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()

def source(rel):
 ACTIVE.add(rel)
 if rel not in SOURCES:
  p=ROOT/rel;SOURCES[rel]={'path':rel,'bytes':p.stat().st_size,'sha256':sha(p)}
 return ROOT/rel

def frame(rel):
 p=source(rel)
 if rel not in CACHE:CACHE[rel]=pd.read_csv(p) if p.suffix=='.csv' else pd.read_parquet(p)
 return CACHE[rel].copy()

def read(rel):return json.loads(source(rel).read_text('utf-8-sig'))
def nav(m,phase='test'):
 return frame(f'output/portfolio_v1/backtests/{phase}/{m}_lambda2/nav.parquet')
def decisions(m):return frame(f'output/portfolio_v1/backtests/test/{m}_lambda2/decisions.parquet')
def performance():return frame('output/portfolio_v1/evaluation/performance.parquet')
def new(*args,**kw):return plt.subplots(*args,layout='constrained',**kw)
def zero(ax):ax.axhline(0,color='.3',lw=.7);polish(ax)
def phases(ax,development=False):
 if development:ax.axvspan(pd.Timestamp('2018-01-01'),pd.Timestamp('2020-01-01'),color='#F3F3F3',zorder=-10)
 for d in ['2020-01-01','2026-01-01']:
  ax.axvline(pd.Timestamp(d),color='.5',ls=':',lw=.8)
 ax.grid(axis='y',color='#E7E7E7',lw=.6)
def footer(fig,text):
 fig.get_layout_engine().set(rect=(0,.08,1,.96))
 fig.text(.03,.018,text,fontsize=10,va='bottom')

def finish(fid,stage,title,caption,fig,plot_data=None,panel_names=None):
 prefix=OUT/'figures'/fid
 audit=save_figure(fig,prefix,panel_context=title,panel_directory=OUT/'single_figures'/fid,panel_names=panel_names);plt.close(fig)
 record={'id':fid,'stage':stage,'title':title,'caption':caption,'png':str(prefix.with_suffix('.png').relative_to(OUT)),
         'svg':str(prefix.with_suffix('.svg').relative_to(OUT)),'sources':sorted(ACTIVE),'text_audit':{k:v for k,v in audit.items() if k not in ['visible_text','prefix','panels']},
         'single_panels':[{'title':p['panel_title'],'png':str(Path(p['prefix']).with_suffix('.png').relative_to(OUT)),
                           'svg':str(Path(p['prefix']).with_suffix('.svg').relative_to(OUT)),
                           'text_audit':{k:v for k,v in p.items() if k not in ['visible_text','prefix','panels']}} for p in audit['panels']]}
 if plot_data is not None:
  if isinstance(plot_data,pd.DataFrame):plot_data=json.loads(plot_data.to_json(orient='records',date_format='iso',double_precision=15))
  p=OUT/'plot_data'/f'{fid}.json';p.parent.mkdir(exist_ok=True);p.write_text(json.dumps(plot_data,ensure_ascii=False,indent=2,default=str),'utf-8');record['plot_data']=str(p.relative_to(OUT))
 RECORDS.append(record);ACTIVE.clear();print('Rendered '+fid,flush=True)

def workflow():
 c=read('config/return_v1.json');read('config/portfolio_v1.json')
 fig,ax=new(figsize=(14,6));ax.set(xlim=(0,14),ylim=(0,6));ax.axis('off')
 boxes=[(.3,3.7,2.6,1.25,'Observed inputs\n126-day window ending today'),(3.7,3.7,2.6,1.25,'S1: current-day Ridge\n8 priors + 8 residual scales'),
        (7.1,3.7,2.6,1.25,'S2: Transformer\nPrior anchor + revision'),(10.5,3.7,3,1.25,'S3: nonlinear readout\n21-day arithmetic return'),
        (10.5,1.1,3,1.25,'GARCH risk allocation\nCovariance + ES budget'),(6.9,1.1,2.8,1.25,'Lagged execution\nNext-session close + fees'),
        (3.3,1.1,2.8,1.25,'Actual portfolio ledger\nWealth, risk and turnover'),(.3,1.1,2.4,1.25,'Evaluation\n1/N benchmark + tests')]
 for x,y,w,h,t in boxes:
  ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.08',fc='#F4F2F8',ec='#6856A0',lw=1.1));ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=12)
 for start,end in [((2.98,4.3),(3.6,4.3)),((6.38,4.3),(7,4.3)),((9.78,4.3),(10.4,4.3)),((12,3.6),(12,2.45)),((10.4,1.7),(9.8,1.7)),((6.8,1.7),(6.2,1.7)),((3.2,1.7),(2.8,1.7))]:
  ax.annotate('',xy=end,xytext=start,arrowprops={'arrowstyle':'->','color':'#555555','lw':1.4})
 ax.plot([1.6,1.6,8.4],[5.02,5.3,5.3],color='#777777',lw=1)
 ax.annotate('',xy=(8.4,5.02),xytext=(8.4,5.3),arrowprops={'arrowstyle':'->','color':'#777777','lw':1})
 ax.text(5,5.33,'126-day feature history to the encoder',ha='center',va='bottom',fontsize=10)
 ax.text(7,5.65,'Complete project workflow',ha='center',fontsize=19)
 ax.text(7,.3,'Company characteristics enter risk modeling; future windows are training targets only.',ha='center',fontsize=11)
 finish('01_workflow','Methods','Complete project workflow','Frozen workflow: no model fitting or strategy changes are introduced by this figure.',fig)

def timing():
 data=read('data/processed_v1/splits/annual_manifest.json');lookup={r['prediction_year']:r for r in data['annual']}
 fig,ax=new(figsize=(13,5.6));years=[2018,2019,2020,2023,2026]
 for k,y in enumerate(years):
  r=lookup[y]['S2'];a=pd.Timestamp(r['first_origin']);b=pd.Timestamp(r['latest_label_end'])
  ax.barh(k,mdates.date2num(b)-mdates.date2num(a),left=mdates.date2num(a),height=.44,color='#BFB5D3',label='Available deep-training history' if k==0 else None)
  start=pd.Timestamp(y,1,1);end=min(pd.Timestamp(y,12,31),pd.Timestamp('2026-11-06'))
  ax.barh(k,mdates.date2num(end)-mdates.date2num(start),left=mdates.date2num(start),height=.44,color='#6856A0' if y<2020 else '#16856D',label='Development prediction' if y==2018 else 'Test / confirmation prediction' if y==2020 else None)
 ax.set(yticks=range(len(years)),yticklabels=[f'{y} model' for y in years],title='Annual expanding training: what each model could know',xlabel='Calendar year')
 ax.xaxis_date();ax.xaxis.set_major_locator(mdates.YearLocator(2));ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'));ax.invert_yaxis();ax.legend(loc='upper right');polish(ax)
 footer(fig,'Training labels must mature before each fit. Development: 2018-2019; primary test: 2020-2025; confirmation: 2026.')
 finish('02_training_timeline','Methods','Training and evaluation timeline','Bars show actual S2 training boundaries from saved manifests. The input length remains 126 days.',fig)

def coverage():
 f=frame('data/processed_v1/market_context.parquet');f=f[f.trade_date.ge('2010-01-01')]
 fig,ax=new(2,1,figsize=(13,7.2),sharex=True)
 ax[0].plot(f.trade_date,f.pool_observed_count,color='#888888',lw=.8,label='Observed historical constituents')
 ax[0].plot(f.trade_date,f.inference_eligible_count,color='#6856A0',lw=.9,label='Eligible forecast stocks');ax[0].set(ylabel='Number of stocks',title='Dynamic universe and forecast eligibility');ax[0].legend(ncol=2)
 ratio=f.inference_eligible_count/np.maximum(f.pool_observed_count,1)
 ax[1].plot(f.trade_date,100*ratio,color='#16856D',lw=.9);ax[1].set(ylabel='Eligible / observed (%)',ylim=(0,105),xlabel='Date')
 for a in ax:phases(a,True)
 footer(fig,'Historical membership is used at each date. Listing history, missingness and trading status restrict eligibility.')
 finish('03_universe_coverage','Data','Universe coverage and eligibility','Coverage is descriptive and uses historical constituents, not the latest constituent list.',fig,f)

def company_coverage():
 d=read('data/processed_v1/company/metadata.json');rows=[r for r in d['annual'] if r['year']>=2010]
 names=['Log market cap','Debt / assets','ROE (TTM)','Operating cash flow / assets','Asset growth','Earnings instability']
 values=np.array([[1-r['member_missing_fraction'][k] for r in rows] for k in d['feature_order']])*100
 missing=100-values;limit=max(1,float(np.ceil(missing.max())))
 fig,ax=new(figsize=(13,4.5));im=ax.imshow(missing,cmap='Purples',aspect='auto',vmin=0,vmax=limit)
 ax.set(yticks=range(6),yticklabels=names,xticks=range(len(rows)),xticklabels=[str(r['year']) for r in rows],title='Missingness of point-in-time company characteristics')
 for i in range(6):
  for j in range(len(rows)):ax.text(j,i,f'{missing[i,j]:.1f}',ha='center',va='center',fontsize=9,color='white' if missing[i,j]>.55*limit else 'black')
 fig.colorbar(im,ax=ax,label='Missing member observations (%)',shrink=.8)
 footer(fig,'Company characteristics are inputs to risk modeling. Disclosure timing and historical versions are respected.')
 finish('04_company_data_coverage','Data','Company-feature data coverage','Each cell is the share of historical member observations with a missing characteristic.',fig,{'years':[r['year'] for r in rows],'features':names,'missing_percent':missing.tolist()})

def rolling_ic():
 fig,ax=new(2,1,figsize=(13,7.5),sharex=True)
 saved=[]
 for method in METHODS:
  f=pd.concat([frame(f'output/return_v1/evaluation/{p}_{method}_daily.parquet') for p in PANELS]).sort_values('decision_date')
  for k,key in enumerate(['IC','RankIC']):ax[k].plot(f.decision_date,f[key].rolling(63,min_periods=30).mean(),color=COLORS[method],lw=1.1,label=LABELS[method])
  f['method']=method;saved.append(f)
 for a,key in zip(ax,['IC','RankIC']):
  phases(a,True);zero(a);a.set(ylabel=f'Mean {key}',title=f'Trailing 63-forecast-date {key}');a.legend(ncol=3,loc='upper left')
 footer(fig,'Correlation coefficients, not accuracy or portfolio returns. Metrics use completed labels within each evaluation segment.')
 finish('05_rolling_IC_RankIC','Return','Rolling IC and RankIC','The rolling window counts forecast observations. Development is shaded; 2026 is separated by a dotted line.',fig,pd.concat(saved))

def return_metrics():
 d=read('output/return_v1/evaluation/summary.json')['panels']['primary_OOS_2020_2025']
 fig,axes=new(2,2,figsize=(12,7));x=np.arange(3)
 for a,key,title in zip(axes.flat,['IC','RankIC','date_mean_MSE','date_mean_MAE'],['Information coefficient','Rank information coefficient','Mean squared error','Mean absolute error']):
  vals=[d[m][key]['mean'] if key in ['IC','RankIC'] else d[m][key] for m in METHODS]
  a.bar(x,vals,color=[COLORS[m] for m in METHODS],width=.6)
  if key in ['IC','RankIC']:a.errorbar(x,vals,yerr=[1.96*d[m][key]['HAC_se'] for m in METHODS],fmt='none',ecolor='#222222',capsize=4,lw=1)
  a.set(xticks=x,xticklabels=[LABELS[m] for m in METHODS],title=title);zero(a)
 footer(fig,'Primary test: 2020-2025. IC intervals: HAC normal approximation (21 lags); descriptive, not search-adjusted.')
 finish('06_return_prediction_metrics','Return','Prediction metrics against simple baselines','Rank correlation improves, but the deep model does not dominate every point-prediction loss.',fig,d)

def annual_ic():
 f=frame('output/return_v1/evaluation/yearly_metrics.parquet');fig,axes=new(2,1,figsize=(13,7),sharex=True)
 for method in METHODS:
  g=f[f.method.eq(method)].sort_values('year')
  for ax,key in zip(axes,['IC','RankIC']):ax.plot(g.year,g[key],marker='o',ms=4,label=LABELS[method],color=COLORS[method],lw=1.2)
 for ax,key in zip(axes,['IC','RankIC']):
  zero(ax);ax.axvline(2019.5,color='.5',ls=':');ax.axvline(2025.5,color='.5',ls=':');ax.set(ylabel=key);ax.legend(ncol=3)
 axes[0].set_title('Prediction performance varies across years');axes[1].set(xlabel='Prediction year',xticks=list(range(2018,2027)))
 footer(fig,'2018-2019: development; 2020-2025: primary test; 2026: partial confirmation year. Only completed labels are scored.')
 finish('07_annual_IC_RankIC','Return','Annual IC and RankIC','Annual means reveal variation hidden by an aggregate IC.',fig,f)

def quintiles():
 d=read('output/return_v1/evaluation/summary.json')['panels'];fig,axes=new(1,2,figsize=(13,4.8));rows=[]
 for ax,panel,title in zip(axes,PANELS[1:],PANEL_NAMES[1:]):
  for m in METHODS:
   vals=[d[panel][m]['quintiles'][str(i)]*100 for i in range(1,6)]
   ax.plot(range(1,6),vals,marker='o',color=COLORS[m],label=LABELS[m],lw=1.3)
   rows += [{'period':panel,'method':m,'quintile':i,'mean_return':v/100} for i,v in zip(range(1,6),vals)]
  ax.set(xticks=range(1,6),xlabel='Predicted-return quintile (low to high)',ylabel='Mean subsequent 21-day return (%)',title=title);zero(ax);ax.legend()
 footer(fig,'Overlapping realized-label summaries, without an execution ledger or costs. These are not tradable strategy returns.')
 finish('08_prediction_quintiles','Return','Returns sorted by predicted-return quintile','Descriptive ranking diagnostic; do not annualize these overlapping quintile returns.',fig,rows)

def label_coverage():
 f=frame('output/return_v1/evaluation/label_coverage.parquet');x=np.arange(len(f));den=f.inference_rows
 fig,ax=new(figsize=(12,4.5));bottom=np.zeros(len(f))
 for key,label,color in [('valid_endpoint_labels','Complete endpoints','#6856A0'),('right_censored_labels','Right-censored','#C6BDD7'),('unobserved_endpoint_within_available_calendar','Missing endpoints','#C17954')]:
  values=100*f[key]/den;ax.bar(x,values,bottom=bottom,color=color,label=label);bottom+=values
 ax.set(xticks=x,xticklabels=f.decision_year.astype(str),ylabel='Share of forecast origins (%)',ylim=(0,105),title='Outcome availability is separate from inference eligibility');ax.legend(ncol=3,loc='lower left');polish(ax)
 footer(fig,'Incomplete outcomes remain in saved predictions. Predictive metrics condition on observable endpoints.')
 finish('09_label_coverage','Return','Prediction and label coverage','The 2026 right edge contains forecasts whose 21-day labels have not matured.',fig,f)

def qlike():
 base=frame('output/risk_v1/evaluation/GARCH_daily_QLIKE.parquet')[['date','QLIKE']];fig,axes=new(2,1,figsize=(13,7));rows=[]
 for m,path in [('GARCH_X','output/risk_v1/evaluation/X_0p01_daily_QLIKE.parquet'),('GJR','output/portfolio_v1/gjr/GJR_daily_QLIKE.parquet'),('GJR_X','output/portfolio_v1/gjr/GJR_X_daily_QLIKE.parquet')]:
  f=frame(path)[['date','QLIKE']].merge(base,on='date',suffixes=('_model','_base'));f['difference']=f.QLIKE_model-f.QLIKE_base;f['model']=m;rows.append(f)
  axes[0].plot(f.date,f.difference.rolling(126,min_periods=63).mean(),color=COLORS[m],ls=STYLES[m],label=LABELS[m],lw=1.2)
  annual=f.groupby(f.date.dt.year).difference.mean();axes[1].plot(annual.index,annual.values,marker='o',color=COLORS[m],ls=STYLES[m],label=LABELS[m])
 axes[0].set(title='Trailing 126-observation QLIKE difference',ylabel='Model minus GARCH');phases(axes[0],True)
 axes[1].set(title='Annual mean QLIKE difference',ylabel='Model minus GARCH',xlabel='Year',xticks=range(2018,2027))
 for a in axes:zero(a);a.legend(ncol=3)
 footer(fig,'Negative favors the alternative. Individual-stock variance loss; not portfolio performance. GJR regularization also differs.')
 finish('10_variance_prediction_QLIKE','Risk','Variance-forecast loss by risk model','QLIKE evaluates conditional variance forecasts on a common set of dated stock returns.',fig,pd.concat(rows))

def company_coefficients():
 f=frame('output/risk_v1/evaluation/quarterly_parameter_history.parquet');f=f[f.model.ne('GARCH')].sort_values('fit_id')
 cols=['log_mcap','debt_to_assets','roe_ttm','ocf_to_avg_assets_ttm','asset_growth_yoy','quarterly_roa_std8'];labels=['Size','Leverage','ROE','Operating cash flow','Asset growth','Earnings instability']
 values=f[cols].to_numpy().T;limit=np.max(np.abs(values));fig,ax=new(figsize=(14,4.5));im=ax.imshow(values,cmap='RdBu_r',vmin=-limit,vmax=limit,aspect='auto')
 ax.set(yticks=range(6),yticklabels=labels,xticks=np.arange(0,len(f),4),xticklabels=f.fit_id.iloc[::4],title='Company characteristics in the GARCH-X long-run variance component')
 fig.colorbar(im,ax=ax,label='Standardized coefficient',shrink=.85)
 footer(fig,'Quarterly pooled estimates. Feature scales are refitted each quarter; missing indicators and financial interaction are omitted here.\nCoefficients describe conditional associations, not causal effects.')
 finish('11_company_risk_coefficients','Risk','Company-risk coefficient history','Six observed company coefficients; supplementary missingness coefficients remain in the saved parameter tables.',fig,f)

def actual_tail():
 f=frame('output/portfolio_v1/backtests/test/GARCH_X_lambda2/daily_actual_holdings_risk.parquet');f=f[f.outcome_complete.eq(True)&f.equity_weight.gt(1e-8)].sort_values('decision_date')
 fig,axes=new(2,1,figsize=(14,7),sharex=True);axes[0].plot(f.decision_date,100*f.actual_market_loss,color='#AAAAAA',lw=.65,label='Next-close market loss')
 for key,label,color,ls in [('raw_VaR95','95% VaR','#6856A0','-'),('raw_ES95','95% ES','#16856D','--')]:axes[0].plot(f.decision_date,100*f[key],label=label,color=color,ls=ls,lw=1)
 hit=f.actual_market_loss>f.raw_VaR95;axes[0].scatter(f.loc[hit,'decision_date'],100*f.loc[hit,'actual_market_loss'],color='#B44D3D',s=10,label='VaR exceedance',zorder=3)
 axes[0].set(ylabel='Loss (%)',title='GARCH-X: tail forecasts for the actual executed holdings');axes[0].legend(ncol=4,loc='upper left')
 axes[1].plot(f.decision_date,100*hit.astype(float).rolling(252,min_periods=200).mean(),color='#6856A0');axes[1].axhline(5,color='.4',ls='--',label='Nominal: 5%');axes[1].set(ylabel='Exceedance rate (%)',title='Trailing 252-observation 95% VaR exceedance rate');axes[1].legend()
 for ax in axes:phases(ax)
 footer(fig,'Risk object: actual post-fill holdings. Outcomes are market valuation losses before the next execution cost; NAV performance is after costs.')
 finish('12_actual_portfolio_VaR_ES','Risk','Actual-holdings VaR and ES','This is the executed GARCH-X strategy, not the legacy full-universe equal-weight probe.',fig,f)

def calibration():
 data=read('output/portfolio_v1/evaluation/actual_holdings_VaR_ES.json');fig,axes=new(2,2,figsize=(13,7));x=np.arange(6);rows=[]
 for col,level in enumerate([.95,.99]):
  f=[next(r for r in data if r['model']==m and r['period']=='primary_OOS' and r['marks']=='all_marks' and r['VaR_level']==level) for m in MODELS];rows+=f
  axes[0,col].bar(x,[100*r['exceedance_rate'] for r in f],color=[COLORS[m] for m in MODELS]);axes[0,col].axhline(100*(1-level),color='.3',ls='--',label='Nominal rate')
  axes[0,col].set(title=f'{int(level*100)}% VaR exceedance rate',ylabel='Exceedance (%)');axes[0,col].legend()
  axes[1,col].plot(x,[r['Kupiec_pvalue'] for r in f],marker='o',color='#6856A0',label='Unconditional coverage')
  axes[1,col].plot(x,[r['Christoffersen_CC_pvalue'] for r in f],marker='s',color='#16856D',label='Conditional coverage');axes[1,col].axhline(.05,color='.4',ls='--')
  axes[1,col].set(yscale='log',ylabel='Approximate p-value',title='Coverage-test evidence');axes[1,col].legend(fontsize=9)
 for ax in axes.flat:ax.set(xticks=x,xticklabels=[LABELS[m] for m in MODELS]);ax.tick_params(axis='x',rotation=22);polish(ax)
 footer(fig,'Primary test: 2020-2025. Rates below nominal can indicate conservatism; clustering can still cause conditional-coverage rejection.')
 finish('13_tail_calibration_comparison','Risk','Tail calibration across actual strategy portfolios','Calibration statistics are computed on each strategy own holdings and market-loss outcomes.',fig,rows)

def evt():
 allframes=[frame(str(p.relative_to(ROOT)).replace('\\','/')) for p in sorted((ROOT/'output/risk_v1/EVT').glob('*.parquet'))]
 f=pd.concat(allframes);f=f[f.threshold_probability.eq(.95)&f.fit_usable.eq(True)]
 pivot=f.pivot(index='industry_code',columns='fit_id',values='shape_xi');values=pivot.to_numpy();lim=np.nanquantile(np.abs(values),.95)
 fig,ax=new(figsize=(14,8));im=ax.imshow(values,aspect='auto',cmap='RdBu_r',vmin=-lim,vmax=lim)
 ax.set(yticks=range(len(pivot)),yticklabels=['Industry '+str(i) for i in pivot.index],xticks=np.arange(0,len(pivot.columns),4),xticklabels=pivot.columns[::4],title='Supplementary EVT study: pooled lower-tail GPD shape')
 fig.colorbar(im,ax=ax,label='Shape parameter xi',shrink=.7)
 footer(fig,'95% POT threshold; industry-pooled standardized innovations. Color limits use the 95th percentile of absolute shape estimates.\nLegacy diagnostic study, not a component of the current portfolio optimizer; pooled observations are not independent.')
 finish('14_legacy_EVT_tail_shape','Legacy risk','Supplementary EVT tail-shape diagnostics','Blank cells denote unavailable or unusable fits. This plot does not assert EVT forecasts drive the final portfolio.',fig,f)

def annual_returns():
 f=frame('output/portfolio_v1/full_history/年度绩效.csv');v=f.pivot(index='model',columns='年份',values='total_return').reindex(MODELS)*100;values=v.to_numpy();limit=np.nanmax(np.abs(values))
 fig,ax=new(figsize=(13,4.7));im=ax.imshow(values,cmap='RdBu',aspect='auto',vmin=-limit,vmax=limit)
 ax.set(yticks=range(6),yticklabels=[LABELS[m] for m in MODELS],xticks=range(9),xticklabels=[str(y) for y in v.columns],title='Annual observed net returns by strategy')
 for i in range(6):
  for j in range(9):ax.text(j,i,f'{values[i,j]:.1f}%',ha='center',va='center',fontsize=10,color='white' if abs(values[i,j])>.55*limit else 'black')
 fig.colorbar(im,ax=ax,label='Observed net return (%)',shrink=.85)
 footer(fig,'2018 starts on 8 January; 2026 ends on 6 November. These are observed period returns, not annualized extrapolations.')
 finish('21_annual_net_returns','Portfolio','Annual net-return heatmap','Account and period conventions match the saved backtest ledger.',fig,f)

def performance_bars():
 f=performance();f=f[f.period.eq('primary_OOS')].set_index('model').reindex(MODELS);fig,axes=new(2,2,figsize=(13,7.5));x=np.arange(6)
 for ax,key,title,mult in zip(axes.flat,['annualized_return','annualized_volatility','Sharpe','maximum_drawdown'],['Geometric annualized return (%)','Annualized volatility (%)','Sharpe ratio','Maximum drawdown (%)'],[100,100,1,100]):
  vals=f[key]*mult;ax.bar(x,vals,color=[COLORS[m] for m in MODELS],width=.62)
  for k,value in enumerate(vals):ax.text(k,value,f'{value:.3f}' if key=='Sharpe' else f'{value:.2f}',ha='center',va='bottom',fontsize=9)
  ax.set(xticks=x,xticklabels=[LABELS[m] for m in MODELS],title=title);ax.tick_params(axis='x',rotation=22);ax.margins(y=.17);polish(ax)
 footer(fig,'Primary test: 2020-2025, after executed trading costs. Risk models share the same return forecasts and portfolio rules.')
 finish('22_primary_portfolio_metrics','Portfolio','Primary-test portfolio metrics','Risk controls lower volatility and drawdown but sacrifice part of the alpha-only return.',fig,f.reset_index())

def trading():
 fig,axes=new(3,1,figsize=(13,8),sharex=True);saved=[]
 for m in ['Alpha_only','GARCH','GARCH_X']:
  f=nav(m);f=f.set_index('date');monthly=f[['turnover_fraction','cost_fraction']].resample('ME').sum();monthly['model']=m;saved.append(monthly.reset_index())
  axes[0].plot(monthly.index,monthly.turnover_fraction,color=COLORS[m],label=LABELS[m],lw=1.1)
  axes[1].plot(monthly.index,100*monthly.cost_fraction,color=COLORS[m],label=LABELS[m],lw=1.1)
 h=frame('output/portfolio_v1/backtests/test/GARCH_X_lambda2/holdings.parquet');s=h.groupby('date').weight.sum();hh=(h.weight*h.weight).groupby(h.date).sum();effective=s*s/hh
 axes[2].plot(effective.index,effective,color='#6856A0',label='GARCH-X effective equity holdings');axes[2].axhline(1/.03,color='.5',ls='--',label='1 / 3% stock cap')
 axes[0].set(ylabel='Two-sided turnover (x NAV)',title='Trading activity and cost of executed orders');axes[1].set(ylabel='Monthly fee fractions (%)');axes[2].set(ylabel='Effective equity holdings')
 for a in axes:phases(a);a.legend(loc='upper right',fontsize=9)
 footer(fig,'Turnover is buys plus sells divided by prior NAV. Fee fractions are summed within month, not a counterfactual no-cost return.\nEffective holdings = squared equity weight / sum of squared stock weights; frozen positions can cause cap deviations.')
 finish('23_turnover_cost_concentration','Portfolio','Turnover, trading cost and diversification','Diagnoses whether portfolio differences are accompanied by changes in turnover and concentration.',fig,pd.concat(saved))

def dynamic():
 f=nav('GARCH_X');d=decisions('GARCH_X');fig,axes=new(2,1,figsize=(13,6.6),sharex=True,gridspec_kw={'height_ratios':[2,1]})
 axes[0].plot(f.date,f.nav,color='#6856A0',lw=1.3,label='GARCH-X net wealth')
 extra=d[d.reason.ne('scheduled')];mark=f.set_index('date').nav.reindex(extra.execution_date)
 axes[0].scatter(extra.execution_date,mark,color='#CB6D38',s=25,zorder=3,label='Additional rebalance execution');axes[0].set(ylabel='Net wealth',title='Scheduled and additional rebalancing in the executed strategy');axes[0].legend()
 for k,(reason,label,color) in enumerate([('scheduled','Scheduled','#777777'),('risk','Risk trigger','#CB6D38'),('cash','Cash trigger','#16856D'),('concentration','Concentration trigger','#6856A0')]):
  g=d[d.reason.eq(reason)];axes[1].scatter(g.execution_date,np.full(len(g),k),marker='|',s=180,color=color,label=f'{label}: {len(g)}')
 axes[1].set(yticks=range(4),yticklabels=['Scheduled','Risk','Cash','Concentration'],ylim=(-.7,3.7),xlabel='Execution date');axes[1].legend(ncol=4,loc='upper left',bbox_to_anchor=(0,-.25),fontsize=9)
 for ax in axes:phases(ax)
 footer(fig,'Decisions use close-t information; execution is no earlier than the next trading close. Counts cover 2020 through 6 November 2026.')
 finish('24_dynamic_rebalancing','Portfolio','Dynamic rebalancing event map','Events come from the saved decision and execution ledger, not retrospectively assigned market turning points.',fig,d)

def uncertainty():
 data=read('output/portfolio_v1/evaluation/paired_Sharpe_bootstrap.json');p=performance();models=['Equal_weight','Alpha_only','GARCH_X','GJR','GJR_X'];fig,axes=new(1,2,figsize=(13,5.4));rows=[]
 for ax,period,title in zip(axes,['primary_OOS','confirmation'],PANEL_NAMES[1:]):
  sub=p[p.period.eq(period)].set_index('model')
  for i,m in enumerate(models):
   r=next(x for x in data if x['period']==period and x['model']==m);point=float(sub.loc[m,'Sharpe']-sub.loc['GARCH','Sharpe']);rows.append({**r,'point':point})
   ax.plot([r['Sharpe_difference_CI_low'],r['Sharpe_difference_CI_high']],[i,i],color=COLORS[m],lw=2);ax.scatter([point],[i],color=COLORS[m],s=30,zorder=3)
  ax.axvline(0,color='.4',ls='--');ax.set(yticks=range(5),yticklabels=[LABELS[m] for m in models],xlabel='Sharpe difference versus GARCH',title=title);ax.invert_yaxis();ax.grid(axis='x',color='#EEEEEE')
 footer(fig,'Paired circular block bootstrap: 63 trading days, 2,000 draws, 95% intervals. No correction for model-search selection.')
 finish('25_paired_Sharpe_uncertainty','Portfolio','Uncertainty in differences from ordinary GARCH','A favorable point estimate does not establish a robust improvement when its interval includes zero.',fig,rows,
        panel_names=['25a_primary_test_2020_2025','25b_confirmation_2026'])

def existing_figures():
 # Regenerate every existing analytical figure, without rerunning evaluation or fitting.
 import return_model.evaluate as return_module
 return_module.OUT=ROOT/'output/return_v1';return_plots=return_module.plots
 before=len(AUDITS)
 for p in PANELS[1:]:
  for m in METHODS:source(f'output/return_v1/evaluation/{p}_{m}_daily.parquet')
 return_plots({});ACTIVE.clear()
 import risk_model.plots as risk_module
 risk_module.OUT=ROOT/'output/risk_v1';make_plots=risk_module.make_plots
 for p in ['daily_reference_probes.parquet','market_risk_overlay.parquet','paired_daily_QLIKE.parquet']:source('output/risk_v1/evaluation/'+p)
 make_plots();adopt('15_legacy_risk_probe','Legacy risk','Legacy equal-weight risk probe',ROOT/'output/risk_v1/evaluation/risk_diagnostics','Independent equal-weight probe and diagnostic budget signal; neither is the executed alpha strategy.')
 import portfolio_model.report as report_module
 report_module.OUT=ROOT/'output/portfolio_v1'
 report_module.cfg=lambda:json.loads((ROOT/'config/portfolio_v1.json').read_text('utf-8'))
 portfolio_plots=report_module.plots
 for m in MODELS:nav(m)
 performance();read('output/portfolio_v1/locked_selection.json');portfolio_plots()
 paths=sorted(ACTIVE)
 adopt('16_test_wealth_drawdown','Portfolio','Test-account wealth, drawdown and Sharpe',ROOT/'output/portfolio_v1/evaluation/portfolio_results','The test account starts in 2020; 2026 continues the same holdings ledger.')
 ACTIVE.update(paths)
 adopt('17_relative_wealth_vs_GARCH','Portfolio','Relative wealth versus ordinary GARCH',ROOT/'output/portfolio_v1/evaluation/risk_model_differences','Same return forecasts and allocation rules; the dotted line marks the 2026 confirmation segment.')
 import portfolio_model.full_history as history_module
 history_module.OUT=ROOT/'output/portfolio_v1';history_module.DEST=history_module.OUT/'full_history'
 history_plots=history_module.plots
 frames={}
 for m in MODELS:
  f=frame(f'output/portfolio_v1/full_history/{m}_逐日完整账本.csv');f['date']=pd.to_datetime(f.date);frames[m]=f
 history_plots(frames);paths=sorted(ACTIVE)
 for fid,name,title,caption in [
  ('18_full_history_wealth_drawdown','全时段净值与回撤','Development, test and confirmation wealth','2020 account reset. The test curve is scaled by terminal development wealth for display only; development is not OOS.'),
  ('19_separate_period_wealth','分阶段净值','Separately normalized wealth by evaluation period','Independent vertical scales. The 2026 opening value is the last 2025 account value, preserving its first observed return.'),
  ('20_individual_strategy_wealth','各模型净值','Individual strategy wealth','Six individual panels with the equal-weight reference. Linked wealth is not an uninterrupted all-period holdings account.')]:
  ACTIVE.update(paths);adopt(fid,'Portfolio',title,ROOT/'output/portfolio_v1/full_history'/name,caption)

def adopt(fid,stage,title,prefix,caption):
 for ext in ['.png','.svg']:shutil.copy2(prefix.with_suffix(ext),OUT/'figures'/(fid+ext))
 a=next(x for x in reversed(AUDITS) if x['prefix']==str(prefix))
 singles=[]
 for i,p in enumerate(a['panels']):
  target=OUT/'single_figures'/fid/f'panel_{i+1:02d}';target.parent.mkdir(parents=True,exist_ok=True)
  for ext in ['.png','.svg']:shutil.copy2(Path(p['prefix']).with_suffix(ext),target.with_suffix(ext))
  singles.append({'title':p['panel_title'],'png':str(target.with_suffix('.png').relative_to(OUT)),'svg':str(target.with_suffix('.svg').relative_to(OUT)),
                  'text_audit':{k:v for k,v in p.items() if k not in ['visible_text','prefix','panels']}})
 RECORDS.append({'id':fid,'stage':stage,'title':title,'caption':caption,'png':'figures/'+fid+'.png','svg':'figures/'+fid+'.svg','sources':sorted(ACTIVE),
                 'text_audit':{k:v for k,v in a.items() if k not in ['visible_text','prefix','panels']},'single_panels':singles});ACTIVE.clear()

def gallery():
 RECORDS.sort(key=lambda x:x['id'])
 for rel,r in SOURCES.items():
  if sha(ROOT/rel)!=r['sha256']:raise RuntimeError('Numerical source mutated: '+rel)
  dst=OUT/'source_data'/rel;dst.parent.mkdir(parents=True,exist_ok=True)
  if dst.resolve()!=(ROOT/rel).resolve():shutil.copy2(ROOT/rel,dst)
 (OUT/'figure_catalog.json').write_text(json.dumps({'figures':RECORDS,'sources':list(SOURCES.values()),'numerical_sources_unchanged':True,'font':'Times New Roman','language':'English'},ensure_ascii=False,indent=2),'utf-8')
 head='''<!doctype html><html lang="en"><meta charset="utf-8"><title>STA4020 Figure Atlas</title><style>body{font-family:"Times New Roman",serif;margin:36px auto;max-width:1200px;color:#171717;background:white}h1{font-size:32px}h2{border-bottom:1px solid #aaa;padding-bottom:6px}article{margin:30px 0 48px}img{width:100%;height:auto;border:1px solid #ddd}p{font-size:17px;line-height:1.45}a{color:#463665}nav a{margin-right:18px}small{font-size:14px}details{margin-top:10px}</style><h1>STA4020 Figure Atlas</h1><p>English text, Times New Roman, 300-dpi PNG and editable SVG. Numerical results are unchanged. Data through 6 November 2026.</p><p>Development: 2018-2019; primary test: 2020-2025; confirmation: 2026. A linked display curve has an account reset in 2020. Legacy risk probes are separate from actual strategy portfolios.</p><nav>'''
 stages=['Methods','Data','Return','Risk','Legacy risk','Portfolio'];body=head+''.join(f'<a href="#{s.replace(" ","_")}">{s}</a>' for s in stages)+'</nav>'
 for stage in stages:
  body+=f'<h2 id="{stage.replace(" ","_")}">{stage}</h2>'
  for r in RECORDS:
   if r['stage']!=stage:continue
   body+=f'<article><h3>{r["id"][:2]}. {html.escape(r["title"])}</h3><a href="{r["png"]}"><img loading="lazy" src="{r["png"]}" alt="{html.escape(r["title"])}"></a><p>{html.escape(r["caption"])}</p><p><a href="{r["png"]}">Combined PNG</a> | <a href="{r["svg"]}">Combined SVG</a></p>'
   if r.get('single_panels'):
    body+='<details><summary>Individual panels</summary><ul>'+''.join(f'<li>{html.escape(p["title"])}: <a href="{p["png"]}">PNG</a> | <a href="{p["svg"]}">SVG</a></li>' for p in r['single_panels'])+'</ul></details>'
   body+='<details><summary>Source data</summary><ul>'+''.join(f'<li>{html.escape(s)}</li>' for s in r['sources'])+'</ul></details></article>'
 (OUT/'index.html').write_text(body+'</html>','utf-8')
 lines=['STA4020 FIGURE ATLAS','English / Times New Roman','',f'{len(RECORDS)} report figures and {sum(len(r.get("single_panels",[])) for r in RECORDS)} standalone panels; PNG at 300 dpi plus editable SVG.','Combined figures are in figures; standalone panels are in single_figures.','Figure 25 includes separately saved primary-test (2020-2025) and confirmation (2026) comparisons.','Open index.html to browse the full collection.','', 'All numerical source files are included under source_data with their project-relative paths.','Source hashes and each figure caption are in figure_catalog.json.','Legacy risk probes, prediction-label summaries and actual portfolio results must not be confused.','']
 lines += [r['id']+' | '+r['title']+'\n'+r['caption']+'\n' for r in RECORDS]
 (OUT/'README.txt').write_text('\n'.join(lines)+'\n','utf-8')
 from PIL import Image,ImageOps,ImageDraw,ImageFont
 font=ImageFont.truetype('C:/Windows/Fonts/times.ttf',22)
 for offset in range(0,len(RECORDS),8):
  subset=RECORDS[offset:offset+8];columns=2 if len(subset)>1 else 1;rows=(len(subset)+columns-1)//columns
  sheet=Image.new('RGB',(900*columns,330*rows),'white');draw=ImageDraw.Draw(sheet)
  for j,r in enumerate(subset):
   x=(j%2)*900;y=(j//2)*330;im=Image.open(OUT/r['png']).convert('RGB');im.thumbnail((870,280))
   sheet.paste(im,(x+(900-im.width)//2,y+35));draw.text((x+20,y+8),r['id'][:2]+'  '+r['title'],font=font,fill='black')
  sheet.save(OUT/f'contact_sheet_{offset//8+1:02d}.png')
 print(json.dumps({'figures':len(RECORDS),'individual_panels':sum(len(r.get('single_panels',[])) for r in RECORDS),'source_files':len(SOURCES),'output':str(OUT),'text_audits_passed':all(not r['text_audit']['issues'] for r in RECORDS)},indent=2),flush=True)

def main():
 global ROOT,OUT
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--source-root',type=Path,default=ROOT,help='Project root or the frozen source_data directory')
 parser.add_argument('--output-dir',type=Path,default=OUT,help='Figure-atlas destination')
 parser.add_argument('--only',choices=['all','workflow'],default='all',help='Targeted workflow redraw retains the existing catalog')
 args=parser.parse_args();ROOT=args.source_root.resolve();OUT=args.output_dir.resolve()
 if args.only=='workflow':
  previous=json.loads((OUT/'figure_catalog.json').read_text('utf-8'))
  RECORDS.extend(r for r in previous['figures'] if r['id']!='01_workflow');SOURCES.update({r['path']:r for r in previous['sources']})
 OUT.mkdir(exist_ok=True);(OUT/'figures').mkdir(exist_ok=True);apply_style()
 if args.only=='workflow':workflow();gallery();return
 for fn in [workflow,timing,coverage,company_coverage,rolling_ic,return_metrics,annual_ic,quintiles,label_coverage,qlike,company_coefficients,actual_tail,calibration,evt,existing_figures,annual_returns,performance_bars,trading,dynamic,uncertainty]:fn()
 gallery()

if __name__=='__main__':main()
