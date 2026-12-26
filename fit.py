import pandas as pd

from physics import load_records, predict_constant, rmse #надо реализовать

DATA = '../data'

if __name__ == '__main__':
    records = load_records(pd.read_csv(f'{DATA}/train.csv'))
    for window in [3, 5, 8, 10, 15, 20, 30]:
        predict = lambda coords, types, steps, w=window: predict_constant(coords, types, steps, w)
        total, per_step = rmse(records, predict)
        print(f'окно {window:2d}: RMSE {total:.4f}', {s: round(v, 3) for s, v in per_step.items()})
