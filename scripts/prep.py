"""
prep.py

Independent re-implementation of the data prep in upstream code/run_cv.py
(lines 37-104) and the LOSO split in code/regression_cv.py. We don't import
upstream code; this only reads their shipped CSVs.
"""
import os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UP = os.path.join(ROOT, 'upstream', 'data_heterogeneity')


def get_loso_cv_data(data, features, target):
    """Same as upstream regression_cv.get_loso_cv_data: hold out each person with >= 30 rows."""
    data = data[features + [target, 'study_id', 'data', 'day']].dropna()
    train, val = [], []
    for s in data.study_id.unique():
        if (data['study_id'] == s).sum() >= 30:
            train.append(data.loc[data['study_id'] != s, :])
            val.append(data.loc[data['study_id'] == s, :])
    return train, val


def load(sl_file=None):
    """sl_file: optional replacement StudentLife CSV (e.g. derived/studentlife_uncorrected.csv)."""
    crosscheck = pd.read_csv(os.path.join(UP, 'data', 'crosscheck_daily_data_cleaned_w_sameday.csv'), index_col=0)
    studentlife = pd.read_csv(sl_file or os.path.join(UP, 'data', 'studentlife_daily_data_cleaned_w_sameday_08282021.csv'))

    ema_cols_crosscheck = [i for i in crosscheck.columns if 'ema' in i]
    ema_cols_studentlife = [i for i in studentlife.columns if 'ema' in i]
    behavior_cols_crosscheck = [
        i for i in crosscheck.columns if i not in ['study_id', 'eureka_id', 'date'] + ema_cols_crosscheck
    ]
    behavior_cols_studentlife = [
        i for i in studentlife.columns if i not in ['study_id', 'eureka_id', 'day'] + ema_cols_studentlife
    ]
    behavior_cols = sorted(set(behavior_cols_crosscheck) & set(behavior_cols_studentlife))
    features = behavior_cols[:]

    crosscheck_temp = crosscheck.copy()
    crosscheck_temp[behavior_cols] = crosscheck_temp[behavior_cols].fillna(0)
    features = [f for f in features if len(crosscheck_temp[f].unique()) > 1]

    studentlife_temp = studentlife[['study_id', 'day'] + behavior_cols + ['ema_Stress_level', 'ema_Sleep_rate']
                                   ].reset_index(drop=True).copy()
    non_sleep_loc_cols = [i for i in behavior_cols if ('loc' not in i) and ('sleep' not in i)]
    studentlife_temp[non_sleep_loc_cols] = studentlife_temp[non_sleep_loc_cols].fillna(0)
    for s in studentlife_temp.study_id.unique():
        temp = studentlife_temp.loc[studentlife_temp.study_id == s, :]
        ind = (studentlife_temp.study_id == s) & pd.isnull(studentlife_temp['sleep_duration'])
        studentlife_temp.loc[ind, 'sleep_duration'] = temp['sleep_duration'].mean()
        studentlife_temp.loc[ind, 'sleep_start'] = temp['sleep_start'].mean()
        studentlife_temp.loc[ind, 'sleep_end'] = temp['sleep_end'].mean()
    studentlife_temp = studentlife_temp.dropna(subset=behavior_cols).reset_index()
    studentlife_temp['ema_STRESSED'] = studentlife_temp['ema_Stress_level'].map({5: 0, 4: 0, 1: 1, 2: 2, 3: 3})
    mn, mx = studentlife_temp['ema_STRESSED'].min(), studentlife_temp['ema_STRESSED'].max()
    studentlife_temp['ema_STRESSED'] = 3 * (studentlife_temp['ema_STRESSED'] - mn) / (mx - mn)
    studentlife_temp['ema_SLEEPING'] = 4 - studentlife_temp['ema_Sleep_rate'].copy().round()

    studentlife_temp['data'] = 'sl'
    crosscheck_temp['data'] = 'cc'
    crosscheck_temp['day'] = pd.to_datetime(crosscheck_temp['date']).dt.tz_localize('US/Eastern')
    crosscheck_temp['study_id'] = 'cc' + crosscheck_temp['study_id'].astype(str)
    studentlife_temp['study_id'] = 'sl' + studentlife_temp['study_id'].astype(str)
    return crosscheck_temp, studentlife_temp, features


def dataset(cc, sl, d):
    if d == 'cc':
        return cc.copy()
    if d == 'sl':
        return sl.copy()
    return pd.concat([cc, sl], axis=0).reset_index(drop=True)
