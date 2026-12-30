"""Raw public files -> hourly regional load (noon to noon) and the effects of the two pricing trials. Raw files are expected in data/raw, see README.md.
python prepare_data.py [portugal_australia] [switzerland] [london] [iflex]   without an argument all four parts are prepared"""
import os, io, sys, zipfile, numpy as np, pandas as pd, pyarrow.parquet as pq, pyarrow.csv as pc, pyarrow.compute as cp
from sklearn.cluster import KMeans
C = os.path.join(os.environ.get('ECHO_DATA', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')), ''); R = C + 'raw/'


def noon(x, t0, start, days): s = int((pd.Timestamp(start) + pd.Timedelta('12h') - pd.Timestamp(t0)) // pd.Timedelta('1h')); y = x[s:s + 24 * days]; assert len(y) == 24 * days; return y.reshape(days, 24)


def meters(f, step, t0, nh):
    out = []; k = 60 // step
    for b in pq.ParquetFile(R + f).iter_batches(batch_size=200):
        for r in b.to_pylist():
            s = pd.Timestamp(r['start']); x = np.asarray(r['target'], 'float32'); off = int((s - t0) // pd.Timedelta(minutes=step)); full = np.full(nh * k, np.nan, 'float32'); a, src = max(off, 0), max(-off, 0); m = min(len(x) - src, nh * k - a)
            if m > 0: full[a:a + m] = x[src:src + m]; out.append(full.reshape(nh, k).sum(1))
    return np.stack(out)


def portugal():
    d = pd.read_csv(io.BytesIO(zipfile.ZipFile(R + 'eld.zip').read('LD2011_2014.txt')), sep=';', decimal=',', index_col=0, parse_dates=True); d = d[d.index >= '2012-01-01']; E = d.values.astype('float32'); E = E[:len(E) // 4 * 4].reshape(-1, 4, E.shape[1]).mean(1); n = len(E) // 24 * 24; E = E[:n]; idx = pd.date_range('2012-01-01', periods=n, freq='h')
    E = E[:, (E > 0).mean(0) > .995]; nrm = E / E.mean(0); lab = KMeans(4, n_init=5, random_state=0).fit_predict(nrm.reshape(-1, 24, E.shape[1]).mean(0).T); order = np.argsort(-np.bincount(lab)); out = {}
    fix = pd.to_datetime(['2012-03-25 01:00', '2013-03-31 01:00', '2014-03-30 01:00', '2012-10-28 01:00', '2013-10-27 01:00', '2014-10-26 01:00'])     # clock changes: the hour is empty in March and doubled in October
    for i in range(3):
        b = nrm[:, lab == order[i]].mean(1)
        for t in np.where(idx.isin(fix))[0]: b[t] = (b[t - 1] + b[t + 1]) / 2
        out[f'PT-{i + 1}'] = (noon(b, '2012-01-01', '2013-05-09', 600), '2013-05-09', int((lab == order[i]).sum()))
    return out


def australia():
    X = meters('aus_0.parquet', 30, pd.Timestamp('2012-01-01'), 900 * 24); s = int((pd.Timestamp('2012-07-10') - pd.Timestamp('2012-01-01')) // pd.Timedelta('1h')); Y = X[:, s:s + 24 * 601]; Y = Y[(~np.isnan(Y)).mean(1) >= .95]; m = np.nanmean(Y, 1); Y, m = Y[m > 1e-3], m[m > 1e-3]
    a = np.nansum(Y, 0) / np.nansum(np.where(np.isnan(Y), 0, m[:, None]), 0); return noon(a, '2012-07-10', '2012-07-10', 600), '2012-07-10', len(m)


def switzerland():
    X = meters('ckw_0.parquet', 15, pd.Timestamp('2021-09-02'), 752 * 24); idx = pd.date_range('2021-09-02', periods=X.shape[1], freq='h'); cut = (idx >= '2022-03-22') & (idx < '2022-04-19'); X, idx = X[:, ~cut], idx[~cut]        # four weeks with values about 30 times too large in this copy
    end = np.where(idx == pd.Timestamp('2023-09-22 12:00'))[0][0]; Y = X[:, end - 600 * 24:end]; t = idx[end - 600 * 24:end]; m = np.nanmean(Y, 1); ok = ((~np.isnan(Y)).mean(1) >= .95) & (np.nanmax(Y, 1) / m < 40) & (m > .01); d = pd.DatetimeIndex(t[::24])
    np.savez(C + 'base_ch.npz', b=np.nanmean(Y[ok] / m[ok][:, None], 0).reshape(600, 24), n=ok.sum(), dow=d.dayofweek.values, doy=d.dayofyear.values)


def london_hourly():
    """raw/lcl/*.csv: the 168 half-hourly files of the Low Carbon London release -> hourly consumption [household, hour], tariff group, first hour"""
    T0, NH = pd.Timestamp('2011-11-01'), 24 * 860; acc, tou = {}, {}; files = sorted(f for f in os.listdir(R + 'lcl') if f.endswith('.csv'))
    if not files: raise SystemExit(f'no csv files of the Low Carbon London release in {R}lcl, see README.md')
    for f in files:
        d = pd.read_csv(R + 'lcl/' + f, usecols=[0, 1, 2, 3]); d.columns = ['id', 'grp', 't', 'kwh']; d['kwh'] = pd.to_numeric(d.kwh, errors='coerce'); d = d.dropna(); tt = pd.to_datetime(d.t.str[:19]); ok = (tt.dt.second == 0) & (tt.dt.minute % 30 == 0); d, tt = d[ok.values], tt[ok]
        d['h'], d['m'] = ((tt - T0) // pd.Timedelta('1h')).values, tt.dt.minute.values; d = d.drop_duplicates(['id', 'h', 'm']); g = d.groupby(['id', 'h']).kwh.agg(['sum', 'count']); g = g[g['count'] == 2]['sum'].reset_index()
        for u, q in g.groupby('id'): acc.setdefault(u, np.full(NH, np.nan, 'float32'))[q.h.values] = q['sum'].values
        tou.update(d.groupby('id').grp.first().to_dict())
    ids = sorted(acc); return np.stack([acc[u] for u in ids]), np.array([tou[u] for u in ids]), T0


def london():
    """load of the homes with a standard tariff and mean load of both groups in the trial year; raw/Tariffs.xlsx: the published price schedule"""
    X, grp, T0 = london_hourly()
    s = int((pd.Timestamp('2012-07-05') - T0) // pd.Timedelta('1h')); Y = X[grp == 'Std'][:, s + 12:s + 12 + 600 * 24]; m = np.nanmean(Y, 1); ok = ((~np.isnan(Y)).mean(1) >= .95) & (m > .01); Y, m = Y[ok], m[ok]; t = pd.date_range('2012-07-05', periods=600)
    np.savez(C + 'base_uk.npz', b=(np.nansum(Y / m[:, None], 0) / (~np.isnan(Y)).sum(0)).reshape(600, 24), n=ok.sum(), dow=t.dayofweek.values, doy=t.dayofyear.values)
    a = int((pd.Timestamp('2013-01-01') - T0) // pd.Timedelta('1h')); Z = X[:, a:a + 365 * 24]; ok = ((~np.isnan(Z)).mean(1) >= .9) & (np.nanmean(Z, 1) > .01); mean = lambda q: (np.nansum(Z[q], 0) / (~np.isnan(Z[q])).sum(0)).reshape(365, 24)
    tr = pd.read_excel(R + 'Tariffs.xlsx'); tr.columns = ['t', 'p']; np.savez(C + 'uk_trial.npz', yt=mean(ok & (grp == 'ToU')), ys=mean(ok & (grp == 'Std')), price=tr.p.map({'Low': 3.99, 'Normal': 11.76, 'High': 67.2}).values.reshape(365, 24, 2).mean(2))


def iflex():
    """hourly means per group, then the effect of every group on every signal day against the control homes of its region, scaled on days without a signal within three weeks"""
    t = pc.read_csv(R + 'iflex_hourly.csv', convert_options=pc.ConvertOptions(include_columns=['ID', 'Date', 'Hour', 'Participation_Phase', 'Demand_kWh', 'Temperature24'], null_values=['NA', ''], strings_can_be_null=True)); d = t.filter(cp.equal(t['Participation_Phase'], 'Phase_2')).to_pandas()
    p = pd.read_csv(R + 'iflex_part.csv'); d = d.merge(p[p.Participation_status_Phase2 == 'OK'][['ID', 'Region', 'Group_Phase2']], on='ID'); u = d.groupby('ID').Demand_kWh.agg(['mean', 'count']); d = d[d.ID.isin(u[(u['mean'] > .05) & (u['count'] > .9 * u['count'].max())].index)]
    g = d.groupby(['Group_Phase2', 'Region', 'Date', 'Hour']).agg(y=('Demand_kWh', 'mean'), n=('Demand_kWh', 'count'), T=('Temperature24', 'mean')).reset_index(); g['Date'] = g.Date.astype(str); g.to_parquet(C + 'iflex_group.parquet')
    days = pd.read_csv(R + 'iflex_days.csv'); days = days[days.Participation_Phase == 'Phase_2']; g['w'] = g.y * g.n; cg = ['Control', 'Ber_Control', 'Bo_Control', 'Os_Control', 'Trom_Control', 'Trond_Control']; c = g[g.Group_Phase2.isin(cg)].groupby(['Region', 'Date', 'Hour'])[['w', 'n']].sum(); c = (c.w / c.n).unstack('Hour'); rows = []
    for (G, Rg), q in g[~g.Group_Phase2.isin(cg)].groupby(['Group_Phase2', 'Region']):
        y = q.pivot(index='Date', columns='Hour', values='y'); n = q.n.median(); ex = days[days.Group == G].set_index('Date').Price_signal; ex.index = ex.index.astype(str); dt = pd.to_datetime(y.index); wk = (dt.dayofweek < 5) & ~((dt >= '2020-12-21') & (dt <= '2021-01-04')); after = set((pd.to_datetime(ex.index) + pd.Timedelta('1D')).strftime('%Y-%m-%d')); base = [a for a, k in zip(y.index, wk) if k and a not in ex.index and a not in after]; cc = c.loc[Rg]
        for a, s in ex.items():
            if a not in y.index: continue
            near = [b for b in base if abs((pd.Timestamp(b) - pd.Timestamp(a)).days) <= 21]; e = cc.loc[a] * (y.loc[near].sum() / cc.loc[near].sum()); ef = (y.loc[a] - e) / e.mean(); rows.append(dict(G=G, R=Rg, d=a, s=s, n=n, **{f'e{h}': ef[h] for h in range(1, 25)}, **{f'b{h}': (e / e.mean())[h] for h in range(1, 25)}))
    pd.DataFrame(rows).dropna().to_parquet(C + 'iflex_effect.parquet')


def portugal_australia(): B = portugal(); B['AU'] = australia(); np.savez(C + 'base_partial.npz', **{k: v[0] for k, v in B.items()}, **{k + '_start': v[1] for k, v in B.items()}, **{k + '_n': v[2] for k, v in B.items()})


if __name__ == '__main__':
    for a in sys.argv[1:] or ('portugal_australia', 'switzerland', 'london', 'iflex'): globals()[a](); print(a, 'prepared', flush=True)
