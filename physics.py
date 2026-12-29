import pandas as pd

LAST_STEP = 29
WINDOW = 5
TYPES = {'A': 0, 'B': 1, 'C': 2}
VAL_STEPS = [40, 50, 60, 75]


def load_records(df):
    """таблица -> словарь {sim_id: (типы частиц, координаты [кадр, частица, x/y])}"""
    records = {}
    for sim_id, g in df.groupby('sim_id'):
        g = g.sort_values(['step', 'particle_id'])
        n = g.particle_id.nunique()
        coords = g[['x', 'y']].to_numpy().reshape(-1, n, 2)
        types = g[g.step == 0].type.map(TYPES).to_numpy()
        records[sim_id] = (types, coords)
    return records


def estimate_state(coords, window=WINDOW, last_step=LAST_STEP):
    """положение на кадре last_step и скорость: прямая по последним window кадрам"""
    t = np.arange(window) - (window - 1) / 2
    recent = coords[last_step - window + 1:last_step + 1]      # window x n x 2
    vel = np.einsum('w,wnc->nc', t, recent) / np.sum(t ** 2)
    pos = recent.mean(axis=0) + vel * (window - 1) / 2
    return pos, vel


def fold(q):
    """любое число зеркальных отражений от стен 0 и 10 (в стартовом bounce() только одно)"""
    return 10 - np.abs(np.mod(q, 20) - 10)


def predict_constant(coords, types, steps, window=WINDOW):
    """постоянная скорость, отражения от стен"""
    pos, vel = estimate_state(coords, window)
    return {s: fold(pos + vel * (s - LAST_STEP)) for s in steps}


def rmse(records, predict, steps=VAL_STEPS):
    """RMSE по всем координатам; predict(coords, types, steps) -> {кадр: положения}"""
    errors = {s: [] for s in steps}
    for types, coords in records.values():
        pred = predict(coords, types, steps)
        for s in steps:
            errors[s].append((pred[s] - coords[s]).ravel())
    total = np.sqrt(np.mean(np.concatenate([np.concatenate(e) for e in errors.values()]) ** 2))
    per_step = {s: float(np.sqrt(np.mean(np.concatenate(e) ** 2))) for s, e in errors.items()}
    return float(total), per_step