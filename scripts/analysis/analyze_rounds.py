import os
# Cross-round analysis (validation only for model comparisons; news-vs-return pattern on 2023 = training data of every fold)
import pandas as pd, numpy as np, glob, json
E=os.environ.get("PL_EXP", "outputs") + "/"
R={'r00':'r00_baseline/results_r00','r01':'r01_residual_gate/results_r01','r02':'r02_excess_target/results_r02',
   'r03':'r03_bge_m3/results_r03','r05':'r05_no_forum/results_r05'}
rows=[]
for k,p in R.items():
    m=pd.read_csv(E+p+'/metrics_all.csv'); m=m[m.backbone.isin(['lstm','transformer'])]
    m['ratio']=m.val_mse/m.val_mse_naive; m['round']=k; rows.append(m)
M=pd.concat(rows)
print('== 1. noise vs effect: val MSE/naive, news variant')
g=M[M.variant=='news'].groupby(['round','backbone','fold']).ratio
seed_sd=g.std().groupby('round').mean()*100
mean=g.mean().unstack('round')
d=(mean.sub(mean['r00'],axis=0)*100)
print('mean seed sd within (backbone,fold) %:'); print(seed_sd.round(3).to_string())
print('mean |delta vs r00| %:'); print(d.abs().mean().round(3).to_string())
print('== 2. per-fold news-price gap % (seed mean), r00 and r05')
for k in ['r00','r05']:
    a=M[M['round'].isin([k,'r00'])]
    nw=M[(M['round']==k)&(M.variant=='news')].groupby(['backbone','fold']).ratio.mean()
    pr=M[(M['round']=='r00')&(M.variant=='price')].groupby(['backbone','fold']).ratio.mean()
    print(k); print(((nw-pr)*100).unstack('fold').round(3).to_string())
print('== 3. best_epoch r00')
r0=M[M['round']=='r00']
print(r0.groupby('variant').best_epoch.describe()[['mean','25%','50%','75%','max']].to_string())
print('== 4. prediction scale (r00 news_lstm seed0, validation not saved -> 2024H1 test preds, std only)')
pp=pd.read_csv(E+'r00_baseline/results_r00/runs/news_lstm/s0/2024H1/predictions.csv')
print('std(yhat)/std(y)=%.3f  corr=%.3f'%(pp.yhat.std()/pp.y.std(), np.corrcoef(pp.yhat,pp.y)[0,1]))
print('== 5. news timing vs returns, 2023 only')
P='data/processed/'
n=pd.read_pickle(P+'news.pkl'); tone=np.load(P+'news_emb_yiyanghkust__finbert-tone-chinese_cls_64_tone.npy')
print('ts hour share (top):'); print(n.ts.dt.strftime('%H:%M').value_counts(normalize=True).head(5).round(3).to_string())
n['s']=tone[n.text_id,1]-tone[n.text_id,2]   # assume [neutral, positive, negative]
px=pd.read_csv(P+'prices_hybrid.csv',dtype={'stock_id':str},parse_dates=['date'])
px=px[(px.date>='2023-01-01')&(px.date<'2024-01-01')].sort_values(['stock_id','date'])
px['r_next']=px.groupby('stock_id').logret.shift(-1)
days=np.sort(px.date.unique())
n=n[(n.ts>='2023-01-01')&(n.ts<'2024-01-01')].copy()
t=n.ts.values; d0=n.ts.dt.normalize().values
close=d0+np.timedelta64(13*60+30,'m')
# trading day the news belongs to: before close on a trading day -> that day (intraday), otherwise -> next trading day (overnight)
idx=np.searchsorted(days, d0, side='left'); is_td=(idx<len(days))&(days[np.minimum(idx,len(days)-1)]==d0)
intraday=is_td&(t<close)
nxt=np.searchsorted(days, d0, side='right')
n['day']=np.where(intraday, days[np.minimum(idx,len(days)-1)], days[np.minimum(nxt,len(days)-1)])
n['kind']=np.where(intraday,'intraday(before 13:30 same day)','after close / non-trading day')
print(n.kind.value_counts(normalize=True).round(3).to_string())
for kind,gk in n.groupby('kind'):
    a=gk.groupby(['stock_id','day']).s.mean().rename('tone').reset_index().rename(columns={'day':'date'})
    j=a.merge(px[['stock_id','date','logret','r_next']],on=['stock_id','date'])
    print(kind,'n=%d corr(tone, return of that day)=%.3f corr(tone, next day)=%.3f'%(len(j),j.tone.corr(j.logret),j.tone.corr(j.r_next)))
print('== 6. after-close news: which part of next day moves? (2023)')
px['gap']=np.log(px.open/px.groupby('stock_id').close.shift(1)); px['intra']=np.log(px.close/px.open)
a=n[n.kind.str.startswith('after')].copy()
h=a.ts.dt.hour; a['bucket']=np.where(a.ts.dt.strftime('%M:%S')=='00:00','exact hour (15:00/16:00 etc, likely date-only)',np.where(h>=13,'13:30-24:00 day t','00:00-09:00 / weekend'))
for b,gb in a.groupby('bucket'):
    x=gb.groupby(['stock_id','day']).s.mean().rename('tone').reset_index().rename(columns={'day':'date'}).merge(px,on=['stock_id','date'])
    print('%-48s n=%5d corr gap=%.3f corr open->close=%.3f'%(b,len(x),x.tone.corr(x.gap),x.tone.corr(x.intra)))
