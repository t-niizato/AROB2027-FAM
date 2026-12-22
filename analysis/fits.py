import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import linregress
def fit_models(p,k,b):
    line=linregress(p,b)
    models={
        'Bayesian-like':(lambda x,k0:x/(x+k0),[1.0],([1e-8],[np.inf])),
        'Hill':(lambda x,K,h:x**h/(x**h+K**h),[1.0,1.0],([1e-8,0.01],[np.inf,10.0])),
        'Exponential':(lambda x,a:1-np.exp(-a*x),[0.5],([1e-8],[np.inf])),
    }
    fitted={}
    for name,(fn,p0,bounds) in models.items():
        pars,_=curve_fit(fn,k,b,p0=p0,bounds=bounds,maxfev=20000)
        residual=b-fn(k,*pars)
        r2=1-np.sum(residual**2)/np.sum((b-b.mean())**2)
        fitted[name]=(fn,pars,r2)
    return line,fitted

def bayesian(x, k0):
    return x / (x + k0)


def hill(x, K, h):
    return x**h / (x**h + K**h)


def hill_saturating(x, beta_max, K, h):
    return beta_max * hill(x, K, h)


def exponential(x, a):
    return 1.0 - np.exp(-a*x)


MODELS = {
    'Bayesian-like': (bayesian, [1.0], ([1e-8], [np.inf]), ['kappa0']),
    'Hill (free upper)': (hill_saturating, [0.8, 0.8, 1.0],
        ([1e-6, 1e-8, 0.01], [1.0, np.inf, 10.0]),
        ['beta_max', 'K', 'h']),
    'Exponential': (exponential, [0.5], ([1e-8], [np.inf]), ['a']),
}


def read_summary(path):
    if not path.is_file():
        raise FileNotFoundError(f'Missing input: {path}')
    with np.load(path, allow_pickle=False) as z:
        for key in ('kappa_mean', 'beta', 'n'):
            if key not in z:
                raise ValueError(f'{path}: missing key {key}')
        x, y, n = (np.asarray(z[k], dtype=float) for k in ('kappa_mean', 'beta', 'n'))
    valid = np.isfinite(x) & np.isfinite(y) & (x > 0) & (n > 0)
    order = np.argsort(x[valid])
    return x[valid][order], y[valid][order], n[valid][order]


def fit_fam(x, y):
    results = {}
    for name, (func, p0, bounds, labels) in MODELS.items():
        popt, pcov = curve_fit(func, x, y, p0=p0, bounds=bounds, maxfev=20000)
        pred = func(x, *popt)
        rss = float(np.sum((y-pred)**2))
        tss = float(np.sum((y-np.mean(y))**2))
        r2 = 1-rss/tss if tss > 0 else np.nan
        aic = len(y)*np.log(max(rss, 1e-15)/len(y)) + 2*len(popt)
        results[name] = dict(func=func, params=popt, cov=pcov, labels=labels, r2=r2, aic=aic)
    best = min(v['aic'] for v in results.values())
    for value in results.values():
        value['delta_aic'] = value['aic']-best
    return results


