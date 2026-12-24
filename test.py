"""
Стартовый код для соревнования «Физика чужого мира».

Бейзлайн «постоянная скорость»: считаем, что каждая частица летит по прямой
с той скоростью, которая была в конце наблюдения, и отскакивает от стен.
Это самое простое решение, его нужно обогнать.

Как запустить:
  1. Скачайте данные с вкладки Data и распакуйте в одну папку.
  2. Положите этот файл в ту же папку и запустите: python starter_baseline.py
  3. Загрузите получившийся submission.csv кнопкой Submit Prediction.
"""
import numpy as np
import pandas as pd

DATA = '.'                                   # папка с файлами соревнования
LAST_STEP = 29                               # последний известный кадр в test
TARGET_STEPS = [40, 50, 60, 75, 90, 110]     # кадры, которые нужно предсказать
WINDOW = 10                                  # по скольким последним кадрам считаем скорость


def fit_state(records, last_step=LAST_STEP, window=WINDOW):
    """Положение на кадре last_step и скорость (в единицах за кадр) для каждой частицы.
    Через последние window кадров проводим прямую: так шум измерений меньше мешает."""
    recent = records[(records.step > last_step - window) & (records.step <= last_step)]
    state = {}
    for (sim_id, pid), g in recent.groupby(['sim_id', 'particle_id']):
        t = g.step.values - last_step
        vx, x0 = np.polyfit(t, g.x.values, 1)
        vy, y0 = np.polyfit(t, g.y.values, 1)
        state[(sim_id, pid)] = (np.array([x0, y0]), np.array([vx, vy]))
    return state


def bounce(q):
    """Отражение от стен коробки [0, 10]."""
    q = np.abs(q)
    q = np.where(q > 10, 20 - q, q)
    return np.clip(q, 0, 10)


def predict(state, steps, last_step=LAST_STEP):
    """Прогноз: летим по прямой с постоянной скоростью."""
    pred = {}
    for (sim_id, pid), (pos, vel) in state.items():
        for s in steps:
            pred[(sim_id, pid, s)] = bounce(pos + vel * (s - last_step))
    return pred


# ---------- локальная проверка на train ----------
# Берём первые 30 кадров обучающих записей как «известные» и сравниваем прогноз
# с тем, что было дальше. В train есть кадры только до 79-го,
# поэтому кадры 90 и 110 так проверить нельзя.
train = pd.read_csv(f'{DATA}/train.csv')
val_steps = [40, 50, 60, 75]
val_pred = predict(fit_state(train), val_steps)
truth = train[train.step.isin(val_steps)]
err = [val_pred[(r.sim_id, r.particle_id, r.step)] - (r.x, r.y) for r in truth.itertuples()]
print(f'Локальный RMSE на train (кадры {val_steps}): {np.sqrt(np.mean(np.square(err))):.4f}')

# ---------- прогноз для test и файл ответа ----------
test = pd.read_csv(f'{DATA}/test.csv')
test_pred = predict(fit_state(test), TARGET_STEPS)

sub = pd.read_csv(f'{DATA}/sample_submission.csv')
parts = sub.id.str.extract(r'(?P<sim_id>te\d+)_p(?P<pid>\d+)_s(?P<step>\d+)_(?P<coord>[xy])')
sub['value'] = [
    test_pred[(sim_id, int(pid), int(step))][0 if coord == 'x' else 1]
    for sim_id, pid, step, coord in parts.itertuples(index=False)
]
sub.to_csv('submission.csv', index=False)
print('Готово: submission.csv,', len(sub), 'строк')
