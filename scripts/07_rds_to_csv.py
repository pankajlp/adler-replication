"""
07_rds_to_csv.py

Parses the Zenodo StudentLife .Rds files (record 3529253) with the pure-Python
`rdata` parser, which reads R's serialization format as data and never
evaluates R code, then writes CSVs to raw/studentlife_csv/.
"""
import os
import sys
import rdata
from prep import ROOT

SRC = os.path.join(ROOT, 'raw', 'studentlife_zenodo', 'dataset_rds')
DST = os.path.join(ROOT, 'raw', 'studentlife_csv')
os.makedirs(DST, exist_ok=True)

for rel in ['sensing/phonelock.Rds', 'EMA/Sleep.Rds']:
    parsed = rdata.parser.parse_file(os.path.join(SRC, rel))
    df = rdata.conversion.convert(parsed, default_encoding='utf8')
    out = os.path.join(DST, os.path.basename(rel).replace('.Rds', '.csv'))
    df.to_csv(out, index=False)
    print(rel, type(df).__name__, df.shape)
    print(df.dtypes.to_string())
    print(df.head(3).to_string(), '\n')
