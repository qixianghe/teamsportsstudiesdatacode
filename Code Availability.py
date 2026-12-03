import pandas as pd
import scipy as sp
from glob import glob
from sklearn import preprocessing
from sklearn.cluster import KMeans, SpectralClustering, DBSCAN
import matplotlib
from matplotlib import pyplot as plt
from tqdm.auto import tqdm   # FIX: works in notebooks and plain scripts (was tqdm.notebook)
import re
from matplotlib.offsetbox import AnchoredText
from numpy import mean, var, reshape
from math import sqrt
from ipywidgets import interact
import json
import numpy as np

import statistics
import seaborn as sns
from scipy import stats
from scipy.stats import chi2_contingency, ttest_ind
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.proportion import proportions_chisquare, proportions_chisquare_allpairs
import statsmodels.discrete.discrete_model as sm

import plotly.express as px
import plotly.figure_factory as ff
from plotly.subplots import make_subplots

from sklearn.mixture import GaussianMixture, BayesianGaussianMixture
from sklearn.model_selection import StratifiedKFold, cross_val_score, KFold
from sklearn import metrics
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA, TruncatedSVD

import plotly.graph_objects as go
import tabulate
from sklearn.model_selection import train_test_split

try:
  display  # already defined in Jupyter/Colab
except NameError:
  from IPython.display import display  # FIX: display() was undefined outside notebooks

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', 40)
pd.set_option('display.expand_frame_repr', False)


def coeffofunalikeability(readlist):
  global coeffunalike
  items = list(readlist)
  n = len(items)
  if n < 2:
    coeffunalike = 0.0
    return coeffunalike
  counts = pd.Series(items).value_counts()
  like_pairs = (counts * (counts - 1) / 2).sum()
  coeffunalike = 1 - like_pairs / (n * (n - 1) / 2)
  return coeffunalike


def figures_to_html(figs, filename):
  with open(filename, 'w') as dashboard:
    dashboard.write("<html><head></head><body>" + "\n")
    for fig in figs:
      inner_html = fig.to_html(include_plotlyjs='cdn').split('<body>')[1].split('</body>')[0]
      dashboard.write(inner_html)
    dashboard.write("</body></html>" + "\n")


# # File links
filelist = ["https://github.com/qixianghe/qixianghe.github.io/blob/master/study2-individualclusterslabelled-k17-1.csv?raw=true",
            "https://github.com/qixianghe/qixianghe.github.io/blob/master/study2-individualclusterslabelled-k17-2.csv?raw=true"]

# Central & Wide -> Offensive and defensive
positiongroups = {'Central-Defender': ['DC'],
                  'Wide-Defender': ['DL', 'DR'],
                  'Central-Midfielder': ['MC', 'DMC', 'AMC'],
                  'Wide-Midfielder': ['DML', 'DMR', 'AML', 'AMR', 'ML', 'MR'],
                  'Forward': ['FW', 'FWL', 'FWR']}

working_masterdf_labeled = pd.concat([pd.read_csv(f, index_col=0) for f in filelist], ignore_index=True)
working_masterdf_labeled.reset_index(inplace=True, drop=True)


######################### AUDIT CHECK FOR NUMBER OF PLAYERS FILTERED OUT ###############################################
# ---------- 0. Master dataset check ----------
df = working_masterdf_labeled
print("Unique players in master:", df['PlayerID'].nunique(), "(expected 4607)")
print("Rows (match-level):", len(df))

# ---------- 1. One row per player-season ----------
# minutes = sum of Playtime across ALL rows that season (not just the primary team's).
g = df.groupby(['PlayerID', 'Year'])
season = pd.concat([
    g['TeamRepresent'].agg(lambda s: s.value_counts().index[0]).rename('team'),
    g['Playtime'].sum().rename('minutes')
], axis=1).reset_index()

# ---------- 2. Attach seasons X-1 and X-2 to each candidate season X ----------
cand = season.rename(columns={'team': 'team_x', 'minutes': 'min_x'})
for k in (1, 2):
    prev = season.copy()
    prev['Year'] = prev['Year'] + k
    prev = prev.rename(columns={'team': f'team_m{k}', 'minutes': f'min_m{k}'})
    cand = cand.merge(prev, on=['PlayerID', 'Year'], how='left')

minMinutes = 1080

# ---------- 3. Funnel helper ----------
def run_funnel(label, base, steps, n_start_players):
    print(f"\n===== {label} =====")
    rows, cur = [], base
    prev_players, prev_rows = n_start_players, None
    for name, cond in steps:
        cur = cur[cond(cur)]
        n_players, n_rows = cur['PlayerID'].nunique(), len(cur)
        rows.append({
            'Stage': name,
            'Player-seasons left': n_rows,
            'Player-seasons removed': (prev_rows - n_rows) if prev_rows is not None else 0,
            'Unique players left': n_players,
            'Unique players lost': prev_players - n_players,
        })
        prev_players, prev_rows = n_players, n_rows
    out = pd.DataFrame(rows)
    display(out)
    return cur

start = [('All player-seasons (every player x year in data)', lambda d: d['PlayerID'].notna())]
has3 = [('Data present in X, X-1 and X-2',
         lambda d: d[['team_x', 'team_m1', 'team_m2']].notna().all(axis=1))]

# ---------- 4. TRANSFER group (RQ 2.1) ----------
transfer_steps = start + has3 + [
    ('Primary team changed X-1 -> X (transfer)',      lambda d: d['team_x'] != d['team_m1']),
    ('Same primary team in X-2 and X-1',              lambda d: d['team_m1'] == d['team_m2']),
    (f'Minutes >= {minMinutes} in BOTH X-1 and X-2',  lambda d: (d['min_m1'] >= minMinutes) & (d['min_m2'] >= minMinutes)),
]
transfer_final = run_funnel("TRANSFER", cand, transfer_steps, df['PlayerID'].nunique())
print("Transfer final: player-seasons =", len(transfer_final),
      "| unique players =", transfer_final['PlayerID'].nunique(), "(expected 455)")

# ---------- 5. NO-TRANSFER group (RQ 2B) ----------
notransfer_steps = start + has3 + [
    ('Same primary team in X-2, X-1 and X',           lambda d: (d['team_x'] == d['team_m1']) & (d['team_m1'] == d['team_m2'])),
    (f'Minutes >= {minMinutes} in BOTH X-1 and X-2',  lambda d: (d['min_m1'] >= minMinutes) & (d['min_m2'] >= minMinutes)),
]
notransfer_final = run_funnel("NO TRANSFER", cand, notransfer_steps, df['PlayerID'].nunique())
print("No-transfer final: player-seasons =", len(notransfer_final),
      "| unique players =", notransfer_final['PlayerID'].nunique(), "(expected 1611)")

import os

# ---------- 7. Position-Pre vs Position-Post   ----------
by_player = {pid: grp for pid, grp in df.groupby('PlayerID')}

def major_position(rows):
    counts = dict.fromkeys(positiongroups, 0)   # same key order => same tie-break as your loops
    for pos in rows['Position']:
        for key, members in positiongroups.items():
            if pos in members:
                counts[key] += 1
    return max(counts, key=counts.get)

def add_positions(final_df, group):
    pre_list, post_list = [], []
    for r in final_df.itertuples():
        p = by_player[r.PlayerID]
        x_rows = p[p['Year'] == r.Year]
        prev_rows = p[p['Year'].isin([r.Year - 1, r.Year - 2])]
        if group == 'transfer':
            # RQ 2.1: post = season X rows + any X-1/X-2 rows for the NEW team; pre = rows for the OLD team only
            post_rows = pd.concat([x_rows, prev_rows[prev_rows['TeamRepresent'] == r.team_x]])
            pre_rows = prev_rows[prev_rows['TeamRepresent'] == r.team_m2]
        else:
            # RQ 2B: post = season X rows; pre = all X-1/X-2 rows
            post_rows = x_rows
            pre_rows = prev_rows
        pre_list.append(major_position(pre_rows))
        post_list.append(major_position(post_rows))
    out = final_df.copy()
    out['Position-Pre'] = pre_list
    out['Position-Post'] = post_list
    return out

def summarise(label, final_df, group, csv_path=None):
    with_pos = add_positions(final_df, group)
    same_pos = with_pos[with_pos['Position-Pre'] == with_pos['Position-Post']]

    summary = pd.DataFrame({
        'Stage': ['Rows in CSV (after minutes filter)', 'After Position-Pre == Position-Post'],
        'Player-seasons': [len(with_pos), len(same_pos)],
        'Unique players': [with_pos['PlayerID'].nunique(), same_pos['PlayerID'].nunique()],
    })
    summary['Player-seasons removed'] = [0, len(with_pos) - len(same_pos)]
    summary['Unique players lost'] = [0, with_pos['PlayerID'].nunique() - same_pos['PlayerID'].nunique()]

    print(f"\n===== {label}: CSV output and position filter =====")
    display(summary)
    print("Position-Pre breakdown after filter (player-seasons):")
    print(same_pos['Position-Pre'].value_counts())

    if csv_path and os.path.exists(csv_path):
        saved = pd.read_csv(csv_path, index_col=0)
        saved_same = saved[saved['Position-Pre'] == saved['Position-Post']]
        print(f"\nSaved file {csv_path}")
        print(f"  rows = {len(saved)}, unique players = {saved['PlayerID'].nunique()}")
        print(f"  after Position-Pre == Position-Post: rows = {len(saved_same)}, "
              f"unique players = {saved_same['PlayerID'].nunique()}")
        print("  matches my reconstruction:",
              saved['PlayerID'].nunique() == with_pos['PlayerID'].nunique())
    else:
        print("\n(Saved CSV not found in working directory - run the RQ section first to compare.)")
    return with_pos, same_pos

transfer_csv, transfer_samepos = summarise(
    "TRANSFER", transfer_final, 'transfer',
    'study2-rq2-flexstab-productivity-avg-4productivityvariables.csv')

notransfer_csv, notransfer_samepos = summarise(
    "NO TRANSFER", notransfer_final, 'notransfer',
    'study2-rq2B-flexstab-productivity-avg-4productivityvariables-NOTRANSFER.csv')

# ---------- 8. Final scoreboard ----------
print("\n===== FINAL UNIQUE PLAYERS =====")
print(f"Transfer    | CSV: {transfer_csv['PlayerID'].nunique():>5} | same position: "
      f"{transfer_samepos['PlayerID'].nunique():>5} | expected 455")
print(f"No transfer | CSV: {notransfer_csv['PlayerID'].nunique():>5} | same position: "
      f"{notransfer_samepos['PlayerID'].nunique():>5} | expected 1611")

# ---------- 6. Players in neither group / both groups ----------
t_ids, n_ids = set(transfer_final['PlayerID']), set(notransfer_final['PlayerID'])
print("\nPlayers in both groups (different years):", len(t_ids & n_ids))


