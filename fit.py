import os
import numpy as np
import pandas as pd
import physics as ph
from scipy.optimize import least_squares

DATA = '../data'
FIT_STEPS = [31, 35, 40, 45, 50, 60, 75]

def to_params(th):
    return dict(lin=th[:3])

def residuals(th, records):
    prm = to_params(th)
    res = []
    for types, coords in records.values():
        pred = ph.simulate(coords, types, FIT_STEPS, prm) #todo
        for s in FIT_STEPS:
            res.append((pred[s] - coords[s]).ravel())
    return np.concatenate(res)


if __name__ == '__main__':
    records = ph.load_records(pd.read_csv(f'{DATA}/train.csv'))
    ids = sorted(records)
    fit_records = {k: records[k] for k in ids[:150]}
    check_records = {k: records[k] for k in ids[1000:1300]}

    th0 = np.array([0.01, 0.01, 0.01])
    scale = np.full(3, 1e-2)
    r = least_squares(residuals, th0, args=(fit_records,), loss='soft_l1', f_scale=0.3, x_scale=scale, bounds=(0, np.inf), max_nfev=int(os.environ.get('NFEV', 12)))
    print('PARAMS =', np.round(r.x, 5).tolist())
    predict = lambda coords, types, steps: ph.simulate(coords, types, steps, to_params(r.x))
    print('RMSE на записях для подгонки:', ph.rmse(fit_records, predict)[0])
    print('RMSE на проверочных записях :', ph.rmse(check_records, predict)[0])
