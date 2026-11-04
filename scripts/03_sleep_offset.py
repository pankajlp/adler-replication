"""
03_sleep_offset.py

StudentLife sleep_duration was shifted per person by
median(self-reported sleep hours - sensed lock duration) over all of that
person's days (cleaning_util.correct_sleep, called with correction='median').

If that matters, person-mean sleep_duration should track the person's
self-reported hours and their mean sleep-quality rating (the target) much more
than in CrossCheck, where no such correction was applied.
"""
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from prep import load, UP
import os

cc, sl, features = load()
raw_sl = pd.read_csv(os.path.join(UP, 'data', 'studentlife_daily_data_cleaned_w_sameday_08282021.csv'))
print('SL EMA sleep columns:', [c for c in raw_sl.columns if 'Sleep' in c])

# Sleep hours EMA is coded 1..19 in StudentLife; upstream maps it with sleep_map, we use the code as an ordinal
sl_rows = raw_sl.dropna(subset=['ema_Sleep_rate', 'sleep_duration'])
sl_rows = sl_rows.assign(target=4 - sl_rows['ema_Sleep_rate'].round())
per = sl_rows.groupby('study_id').agg(
    sleep_dur=('sleep_duration', 'mean'),
    sleep_hour_ema=('ema_Sleep_hour', 'mean'),
    target=('target', 'mean'),
    n=('target', 'size'),
)
per = per[per.n >= 30]
print(f'\nStudentLife, people with >= 30 sleep EMAs: {len(per)}')
print('person-mean sleep_duration vs person-mean self-reported hours (EMA code): '
      'r=%.2f p=%.3g' % pearsonr(per.sleep_dur, per.sleep_hour_ema))
print('person-mean sleep_duration vs person-mean sleep quality (target):         '
      'r=%.2f p=%.3g' % pearsonr(per.sleep_dur, per.target))

# Within-person (day-level, person-centered) relation for comparison
d = sl_rows[sl_rows.study_id.isin(per.index)].copy()
for c in ['sleep_duration', 'ema_Sleep_hour', 'target']:
    d[c + '_wc'] = d[c] - d.groupby('study_id')[c].transform('mean')
print('within-person sleep_duration vs self-reported hours: r=%.2f' % d[['sleep_duration_wc', 'ema_Sleep_hour_wc']].corr().iloc[0, 1])
print('within-person sleep_duration vs sleep quality:       r=%.2f' % d[['sleep_duration_wc', 'target_wc']].corr().iloc[0, 1])

# Same person-level check in CrossCheck (no EMA-based correction there)
c = cc.dropna(subset=['ema_SLEEPING'])
per_cc = c.groupby('study_id').agg(sleep_dur=('sleep_duration', 'mean'), target=('ema_SLEEPING', 'mean'),
                                   n=('ema_SLEEPING', 'size'))
per_cc = per_cc[per_cc.n >= 30]
print(f'\nCrossCheck, people with >= 30 sleep EMAs: {len(per_cc)}')
print('person-mean sleep_duration vs person-mean sleep quality: r=%.2f p=%.3g' % pearsonr(per_cc.sleep_dur, per_cc.target))

# Spread of sleep_duration between vs within person in each dataset
for name, df, tgt in [('SL', sl_rows[sl_rows.study_id.isin(per.index)], 'target'), ('CC', c[c.study_id.isin(per_cc.index)], 'ema_SLEEPING')]:
    between = df.groupby('study_id')['sleep_duration'].mean().std()
    within = (df['sleep_duration'] - df.groupby('study_id')['sleep_duration'].transform('mean')).std()
    print(f'{name}: sleep_duration SD between people={between:.2f}  within={within:.2f}')
