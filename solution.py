"""
Обертка над файлом physics_1
"""
import numpy as np
import pandas as pd

# импорт функций из physics_v1
"""
load_records()     - преобразование DataFrame в удобный массив
rmse()             - считывание RMSE
predict_constant() - прогноз по модели с постоянной скоростью
"""
from physics_v1 import load_records, rmse, predict_constant

DATA = '../data'
TARGET_STEPS = [40, 50, 60, 75, 90, 110]

# обертка predict
def predict(coords, types, steps):
    return predict_constant(coords, types, steps)

# запуск локальной проверки на train
train = load_records(pd.read_csv(f'{DATA}/train.csv'))
total, per_step = rmse(train, predict)
print(f'Локальный RMSE на train (кадры 40-75): {total:.4f}', {s: round(v, 3) for s, v in per_step.items()})

# прогноз для test
test = load_records(pd.read_csv(f'{DATA}/test.csv'))
pred = {sim_id: predict(coords, types, TARGET_STEPS) for sim_id, (types, coords) in test.items()}

# формирование файла submission.csv
sub = pd.read_csv(f'{DATA}/sample_submission.csv')
parts = sub.id.str.extract(r'(?P<sim_id>te\d+)_p(?P<pid>\d+)_s(?P<step>\d+)_(?P<coord>[xy])')
sub['value'] = [
    pred[sim_id][int(step)][int(pid), 0 if coord == 'x' else 1]
    for sim_id, pid, step, coord in parts.itertuples(index=False)
]
sub.to_csv('submission.csv', index=False)
print('Готово: submission.csv,', len(sub), 'строк')