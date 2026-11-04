"""
model.py

Independent re-implementation of upstream regression_cv.scale_data /
nearest_neighbor / train_validate_model (GBT only, as in the paper).
"""
import itertools
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

PARAM_GRID = {
    'loss': ['huber'],
    'learning_rate': [0.001, 0.01, 0.1, 1.0],
    'n_estimators': [20, 100, 1000],
    'max_depth': [3, 7, 10],
    'random_state': [42],
}
SMOTE_OPTS = [True, False]
NEIGHBOR_OPTS = [None, 5, 10, 50, 100, 500]


def param_combinations(grid=PARAM_GRID):
    keys = list(grid.keys())
    return [dict(zip(keys, v)) for v in itertools.product(*grid.values())]


def scale_data(train, val, features, target, neighbors=None, smote=False):
    train = train[features + [target, 'study_id', 'data']].dropna()
    sc = StandardScaler().fit(train[features])
    train_norm = pd.DataFrame(sc.transform(train[features]), columns=features)
    train_norm[target] = train[target].values
    if smote:
        X, y = SMOTE(random_state=42).fit_resample(train_norm[features], train_norm[target])
        train_norm = X
        train_norm[target] = y.values
    val = val[features + [target, 'study_id', 'data']].dropna()
    val_norm = pd.DataFrame(sc.transform(val[features]), columns=features)
    val_norm[target] = val[target].values
    if neighbors is not None:
        # Upstream uses the held-out person's features (not labels) to pick training rows
        nn = NearestNeighbors(n_neighbors=neighbors).fit(train_norm[features])
        idx = np.unique(nn.kneighbors(X=val_norm[features])[1].flatten())
        train_norm = train_norm.iloc[idx, :].reset_index(drop=True)
    return train_norm, val_norm


def fit_predict(train, val, features, target, params, smote, neighbors):
    tr, va = scale_data(train, val, features, target, neighbors=neighbors, smote=smote)
    model = GradientBoostingRegressor(**params)
    model.fit(tr[features], tr[target])
    return va[target].values, model.predict(va[features])
