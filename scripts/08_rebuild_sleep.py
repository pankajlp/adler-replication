"""
08_rebuild_sleep.py

Rebuilds StudentLife nightly sleep from raw phone-lock data with the same steps
as upstream cleaning_util.clean_sleep_data(cutoff_duration=15, start_time=23,
correction='median'), including its quirks (Timedelta.seconds drops whole days).

Outputs:
  derived/sl_sleep_offsets.csv    per-person median(self-report hours - sensed), i.e. the correction
  derived/sl_sleep_nightly.csv    rebuilt nightly sleep, raw and corrected
  derived/studentlife_uncorrected.csv
      upstream's shipped StudentLife file with sleep_duration minus each person's offset.
      The correction is one constant per person, and upstream's later steps (3-day mean,
      person-mean fill) keep that constant, so this equals rebuilding without the correction.
Also checks the rebuild against the shipped 3-day features.
"""
import datetime
import os
import numpy as np
import pandas as pd
from prep import ROOT, UP

RAW = os.path.join(ROOT, 'raw', 'studentlife_csv')
OUT = os.path.join(ROOT, 'derived')
SLEEP_MAP = {k: 3 + 0.5 * (k - 1) for k in range(1, 20)}  # upstream sleep_map: 1 -> 3h ... 19 -> 12h


def localize(ts):
    return pd.to_datetime(list(ts), unit='s').tz_localize('UTC').tz_convert('US/Eastern')


def filter_short_unlocks(df, cutoff_duration):
    """Upstream filter_short_unlocks, same logic (recursive merge of short unlocks)."""
    while True:
        callback = False
        start_est, end_est = [df.loc[0, 'start_est']], []
        ind = 1
        while ind < df.shape[0]:
            if (df.loc[ind, 'start_est'] - df.loc[ind - 1, 'end_est']).seconds < cutoff_duration:
                end_est.append(df.loc[ind, 'end_est'])
                callback = True
                if ind < (df.shape[0] - 2):
                    start_est.append(df.loc[ind + 1, 'start_est'])
                ind += 2
            else:
                end_est.append(df.loc[ind - 1, 'end_est'])
                if ind < (df.shape[0] - 1):
                    start_est.append(df.loc[ind, 'start_est'])
                ind += 1
        if start_est[-1] == df.iloc[-1]['start_est']:
            end_est.append(df.iloc[-1]['end_est'])
        df = pd.DataFrame({'start_est': start_est, 'end_est': end_est})
        if not callback:
            return df


def sleep_epochs(t):
    start = t.floor('d') - datetime.timedelta(hours=4) if t.hour <= 7 else t.floor('d') + datetime.timedelta(hours=20)
    return ((t - start).seconds / 3600) * 8


def day_for_sleep(t):
    return t.floor('d') if t.hour <= 7 else t.floor('d') + datetime.timedelta(days=1)


def nightly_sleep(lock, cutoff_duration=15, start_time=23):
    out = []
    for uid, df in lock.groupby('uid', sort=True):
        df = df.reset_index(drop=True)
        df = pd.DataFrame({'start_est': localize(df.start_timestamp), 'end_est': localize(df.end_timestamp)})
        f = filter_short_unlocks(df, cutoff_duration)
        f['lock_duration'] = f['end_est'] - f['start_est']
        f = f.loc[(f['start_est'].dt.hour >= start_time) | (f['start_est'].dt.hour < 7)]
        f = f.sort_values('start_est').reset_index(drop=True)
        if f.empty:  # no night-time locks at all (uid 39)
            continue
        period, curr = [0], 0
        for i in range(1, len(f)):
            if (f.loc[i, 'start_est'] - f.loc[i - 1, 'start_est']).seconds // 3600 > (start_time - 7):
                curr += 1
            period.append(curr)
        f['period'] = period
        f = f.loc[f.groupby('period')['lock_duration'].idxmax()]
        out.append(pd.DataFrame({
            'study_id': int(uid),
            'day': pd.DatetimeIndex(f.start_est.apply(day_for_sleep)),
            'sleep_start': f.start_est.apply(sleep_epochs).values,
            'sleep_end': f.end_est.apply(sleep_epochs).values,
            'sleep_duration_raw': (f['lock_duration'].dt.seconds / 3600).values,
        }))
    return pd.concat(out, ignore_index=True)


def ema_sleep(ema):
    """Upstream prep_studentlife_df (drops rows with ANY NaN, incl. location) + daily mean."""
    e = ema.copy()
    e['study_id'] = e['uid'].astype(int)
    e['day'] = localize(e['timestamp']).floor('d')
    e = e.drop(columns=['uid']).dropna()
    return e.groupby(['study_id', 'day'], as_index=False)[['hour', 'rate', 'social']].mean()


def main():
    lock = pd.read_csv(os.path.join(RAW, 'phonelock.csv'))
    ema = ema_sleep(pd.read_csv(os.path.join(RAW, 'Sleep.csv')))
    night = nightly_sleep(lock)

    # Upstream correct_sleep: merge on (study_id, day), map daily-mean hour code (non-integers -> NaN), median err
    m = night.merge(ema.assign(sleep_hour=ema['hour'].map(SLEEP_MAP))[['study_id', 'day', 'sleep_hour']],
                    on=['study_id', 'day']).dropna()
    m['err'] = m['sleep_hour'] - m['sleep_duration_raw']
    offsets = m.groupby('study_id').agg(offset=('err', 'median'), n_nights=('err', 'size')).reset_index()
    night = night.merge(offsets[['study_id', 'offset']], on='study_id', how='left')
    night['sleep_duration_corrected'] = night['sleep_duration_raw'] + night['offset']
    offsets.to_csv(os.path.join(OUT, 'sl_sleep_offsets.csv'), index=False)
    night.to_csv(os.path.join(OUT, 'sl_sleep_nightly.csv'), index=False)
    print('offset (hours) summary over people:')
    print(offsets.offset.describe().round(2).to_string())

    # Check against shipped 3-day features: mean over nights in [day-2, day]
    shipped = pd.read_csv(os.path.join(UP, 'data', 'studentlife_daily_data_cleaned_w_sameday_08282021.csv'))
    shipped['day_ts'] = pd.to_datetime(shipped['day'], utc=True).dt.tz_convert('US/Eastern')
    night_idx = {s: g.set_index('day') for s, g in night.groupby('study_id')}
    rb_dur, rb_start = [], []
    for s, d in zip(shipped.study_id, shipped.day_ts):
        g = night_idx.get(s)
        if g is None:
            rb_dur.append(np.nan); rb_start.append(np.nan); continue
        w = g[(g.index >= d - datetime.timedelta(days=2)) & (g.index <= d)]
        rb_dur.append(w.sleep_duration_corrected.mean() if len(w) else np.nan)
        rb_start.append(w.sleep_start.mean() if len(w) else np.nan)
    shipped['rb_dur'], shipped['rb_start'] = rb_dur, rb_start
    both = shipped.dropna(subset=['sleep_duration', 'rb_dur'])
    for a, b in [('sleep_duration', 'rb_dur'), ('sleep_start', 'rb_start')]:
        close = np.isclose(both[a], both[b], atol=1e-6)
        print(f'{a}: rebuilt matches shipped in {close.mean():.1%} of {len(both)} rows '
              f'(r = {np.corrcoef(both[a], both[b])[0, 1]:.4f})')
    print('rows with shipped sleep but no rebuilt nights:', shipped.sleep_duration.notna().sum() - len(both))

    # Write the uncorrected version of the shipped file
    unc = shipped.drop(columns=['day_ts', 'rb_dur', 'rb_start']).merge(offsets[['study_id', 'offset']],
                                                                     on='study_id', how='left')
    unc['sleep_duration'] = unc['sleep_duration'] - unc['offset'].fillna(0)
    unc.drop(columns=['offset']).to_csv(os.path.join(OUT, 'studentlife_uncorrected.csv'), index=False)
    print('people with no offset (left unchanged):', sorted(set(shipped.study_id) - set(offsets.study_id)))


if __name__ == '__main__':
    main()
