"""
01_sanity.py

1. Counts participants / EMAs per dataset and target vs. the paper
   (CC: 51 people, 5,665 EMAs; SL: 15 people sleep / 597, 9 people stress / 307).
2. Checks whether upstream run_cv.py's arg list unpacks in train_validate_model.
3. Looks at the target value distributions after their recoding.
"""
import numpy as np
import pandas as pd
from prep import load, dataset, get_loso_cv_data

cc, sl, features = load()
print('n features:', len(features))
print(features)

for d in ['cc', 'sl']:
    for target in ['ema_SLEEPING', 'ema_STRESSED']:
        data = dataset(cc, sl, d)
        t, v = get_loso_cv_data(data=data, features=features, target=target)
        n_val = sum(len(x) for x in v)
        print(f'{d} {target}: folds={len(v)}  test EMAs={n_val}  '
              f'train rows (fold 1)={len(t[0])}  all rows={data[features + [target]].dropna().shape[0]}')

print()
print('SL target values:')
print(sl['ema_STRESSED'].value_counts(dropna=False).sort_index())
print(sl['ema_SLEEPING'].value_counts(dropna=False).sort_index())
print('CC target values:')
print(cc['ema_STRESSED'].value_counts(dropna=False).sort_index())
print(cc['ema_SLEEPING'].value_counts(dropna=False).sort_index())

# Duplicate (study_id, day) rows: the notebook pivots on day, which averages them
for name, df in [('cc', cc), ('sl', sl)]:
    dup = df.duplicated(subset=['study_id', 'day']).sum()
    print(f'{name}: duplicated (study_id, day) rows = {dup}')

# Upstream arg list: [m, params, t, m, features, target, v, smote, neighbors] + [counter]
data = dataset(cc, sl, 'sl')
t, v = get_loso_cv_data(data=data, features=features, target='ema_SLEEPING')
m, params = 'gbt', {'loss': 'huber', 'learning_rate': 0.1, 'n_estimators': 20, 'max_depth': 3, 'random_state': 42}
arg = [m, params, t[0], m, features, 'ema_SLEEPING', v[0], False, None, 1]
print('\nupstream arg list length:', len(arg), '(train_validate_model unpacks 9)')
try:
    m_, params_, train_, features_, target_, val_, smote_, neighbors_, curr_ = arg
    print('unpack OK')
except ValueError as e:
    print('unpack fails:', e)
