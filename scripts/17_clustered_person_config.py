"""Combined vs single with every person x config result kept, clustered by person.

Dan Adler's point (email, 2026-11-04): averaging each person's error over configs drops
how performance varies across models within a person. This keeps all 432 per-person
MAEs per person and runs the same clustered Wilcoxon (Rosner-Glynn-Lee) with the person
as the cluster, so within-person correlation across configs is accounted for.
"""
import os
import sys
from importlib import import_module

sys.path.insert(0, os.path.dirname(__file__))
an = import_module('06_analyze')


def main():
    df = an.load_grid()
    pm = df.groupby(['target', 'dataset', 'config', 'study_id', 'train']).ae.mean().unstack('train').reset_index()
    print('target        ds  people  rows    mean gain  Z      p (one-sided, combined better)')
    for (t, ds), x in pm.groupby(['target', 'dataset']):
        z, p = an.rosner_test(x, 'single', 'both', 'study_id')
        print(f'{t:13s} {ds}  {x.study_id.nunique():6d}  {len(x):5d}  {(x.single - x.both).mean():9.4f}  {z:5.2f}  {p:.3f}')


if __name__ == '__main__':
    main()
