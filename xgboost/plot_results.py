"""Vẽ hình cho kết quả XGBoost (KHÔNG train lại).

Đọc tuning_results.csv, breakdown_metrics.csv và checkpoint đã lưu, rồi lưu hình vào outputs/figures/:
  fig_xgb_tuning.png          – Validation MSE của 20 experiment, tô màu theo objective
  fig_xgb_importance.png      – Feature importance (gain) của mô hình được chọn
  fig_xgb_overall.png         – MAE / RMSE / WAPE trên valid và test, mô hình tốt nhất của mỗi objective
  fig_xgb_breakdown.png       – WAPE trên test theo category và theo phase khuyến mãi
  fig_xgb_pred_vs_actual.png  – Tổng lượng bán theo ngày: thực tế vs dự báo (valid + test), Food / Household

Hình cuối cần dựng lại feature (chạy phần 1–3 của xgboost_train.py như evaluate_breakdown.py, mất vài phút);
thêm --skip-pred để bỏ qua hình đó.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, xgboost as xgb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

HERE = Path(__file__).resolve().parent
OUT = HERE / 'outputs'
FIG = OUT / 'figures'; FIG.mkdir(exist_ok=True)
SKIP_PRED = '--skip-pred' in sys.argv

# Màu: cùng style với regression_sem; 4 objective dùng 4 slot categorical đầu theo thứ tự cố định
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
C_FOOD, C_HH = '#2a78d6', '#eb6834'                        # giống regression_sem: Food = xanh, Household = cam
OBJ_ORDER = ['tweedie1.2', 'tweedie1.4', 'tweedie1.6', 'mse']
OBJ_LABEL = {'tweedie1.2': 'Tweedie p=1.2', 'tweedie1.4': 'Tweedie p=1.4', 'tweedie1.6': 'Tweedie p=1.6',
             'mse': 'MSE (squarederror)'}
OBJ_COLOR = dict(zip(OBJ_ORDER, ['#257de0', '#f47230', '#00b894', '#f2a600']))
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.dpi': 200})


def top_legend(fig, ax, ncol=4):
    """Legend chung cho cả figure, đặt ngay dưới suptitle để không đè lên dữ liệu."""
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc='upper left', bbox_to_anchor=(0.01, 0.935), ncol=ncol, frameon=False, fontsize=9)


def title(ax, text):
    ax.set_title(text, loc='left', fontsize=10.5, color=INK, fontweight='bold')


def save(fig, name, rect=None):
    fig.tight_layout(rect=rect); fig.savefig(FIG / name); plt.close(fig)
    print('saved', FIG / name)


tuning = pd.read_csv(OUT / 'tuning_results.csv')
tuning['group'] = tuning['experiment'].str.replace(r'_(base|rs\d+)$', '', regex=True)
tuning = tuning.sort_values('best_val_mse').reset_index(drop=True)
BEST = tuning.loc[0, 'experiment']
bd = pd.read_csv(OUT / 'breakdown_metrics.csv')
MODELS = bd.drop_duplicates('objective').set_index('objective')['experiment'].to_dict()   # objective -> experiment


# ======================================================================
# 1. Tuning: dot plot Validation MSE (trục không bắt đầu từ 0 nên dùng điểm, không dùng cột)
fig, ax = plt.subplots(figsize=(7.6, 6.0))
y = np.arange(len(tuning))[::-1]
for g in OBJ_ORDER:
    m = tuning['group'].eq(g).values
    ax.scatter(tuning.loc[m, 'best_val_mse'], y[m], s=46, color=OBJ_COLOR[g], label=OBJ_LABEL[g],
               edgecolor='white', linewidth=1.5, zorder=3)
for yi, (_, r) in zip(y, tuning.iterrows()):
    ax.hlines(yi, tuning['best_val_mse'].min() - 0.3, r['best_val_mse'], color=GRID, lw=0.8, zorder=1)
ax.set_yticks(y, tuning['experiment'])
lab = ax.get_yticklabels()[0]; lab.set_fontweight('bold'); lab.set_color(INK)   # dòng đầu (y lớn nhất) = BEST
ax.text(tuning.loc[0, 'best_val_mse'] + 0.15, y[0], f"{tuning.loc[0, 'best_val_mse']:.2f}  selected",
        va='center', fontsize=8.5, color=INK)
ax.set_xlabel('Validation MSE (lower is better)')
ax.xaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.legend(frameon=False, loc='upper right', title='Objective', title_fontsize=9, fontsize=9)
title(ax, f'XGBoost tuning: {len(tuning)} experiments ranked by validation MSE')
save(fig, 'fig_xgb_tuning.png')


# ======================================================================
# 2. Feature importance (gain) của mô hình được chọn
bst = xgb.Booster(); bst.load_model(str(OUT / 'checkpoints' / f'{BEST}.json'))
gain = pd.Series(bst.get_score(importance_type='total_gain')).sort_values(ascending=False)
share = gain / gain.sum() * 100
TOP = 20
top = share.head(TOP)[::-1]
fig, ax = plt.subplots(figsize=(7.6, 6.0))
ax.barh(np.arange(len(top)), top.values, 0.7, color=OBJ_COLOR['tweedie1.2'])
for i, v in enumerate(top.values):
    ax.text(v + 0.3, i, f'{v:.1f}%', va='center', fontsize=8, color=INK)
ax.set_yticks(np.arange(len(top)), top.index)
ax.set_xlabel('Share of total gain (%)')
ax.xaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
title(ax, f'Top {TOP} features by gain – {BEST} (top {TOP} = {top.sum():.0f}% of gain)')
save(fig, 'fig_xgb_importance.png')
share.rename('gain_share_pct').to_csv(OUT / 'feature_importance_gain.csv', index_label='feature')


# ======================================================================
# 3. Tổng thể: MAE / RMSE / WAPE trên valid và test
ov = bd[bd.by == 'overall']
fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.2))
x = np.arange(2); w = 0.2
for ax, met in zip(axes, ['MAE', 'RMSE', 'WAPE']):
    for i, g in enumerate(OBJ_ORDER):
        vals = [ov[(ov.split == s) & (ov.objective == g)][met].iloc[0] for s in ['valid', 'test']]
        vals = np.array(vals) * (100 if met == 'WAPE' else 1)
        ax.bar(x + (i - 1.5) * w, vals, w - 0.02, color=OBJ_COLOR[g], label=OBJ_LABEL[g])
    ax.set_xticks(x, ['Valid', 'Test'])
    ax.set_ylabel(met + (' (%)' if met == 'WAPE' else ''))
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    title(ax, met)
fig.suptitle('Overall error of the best model per objective', x=0.01, ha='left', fontsize=12,
             color=INK, fontweight='bold')
top_legend(fig, axes[0])
save(fig, 'fig_xgb_overall.png', rect=[0, 0, 1, 0.9])


# ======================================================================
# 4. WAPE trên test theo category và phase khuyến mãi
PHASES = ['pre_1_3', 'during', 'post_1_3', 'post_4_7', 'other']
te = bd[bd.split == 'test']
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={'width_ratios': [2, 5]})
for ax, (col, groups, ttl) in zip(axes, [('category', ['food', 'household'], 'By category'),
                                         ('phase', PHASES, 'By promotion phase')]):
    x = np.arange(len(groups))
    for i, g in enumerate(OBJ_ORDER):
        sub = te[(te.by == col) & (te.objective == g)].set_index('group')
        ax.bar(x + (i - 1.5) * w, sub.loc[groups, 'WAPE'] * 100, w - 0.02, color=OBJ_COLOR[g], label=OBJ_LABEL[g])
    ax.set_xticks(x, [s.capitalize() if col == 'category' else s for s in groups])
    ax.set_ylabel('Test WAPE (%)')
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    title(ax, ttl)
fig.suptitle('Test WAPE by category and promotion phase (lower is better)', x=0.01, ha='left', fontsize=12,
             color=INK, fontweight='bold')
top_legend(fig, axes[1])
save(fig, 'fig_xgb_breakdown.png', rect=[0, 0, 1, 0.9])


# ======================================================================
# 5. Thực tế vs dự báo theo ngày (cần dựng lại feature)
if SKIP_PRED:
    print('Bỏ qua fig_xgb_pred_vs_actual.png (--skip-pred)'); sys.exit(0)

src = (HERE / 'xgboost_train.py').read_text(encoding='utf-8')
prep = src.split('# 4. Tuning')[0].replace('__file__', repr(str(HERE / 'xgboost_train.py')))
ns = {}
exec(compile(prep, 'xgboost_train.py[prep]', 'exec'), ns)
df, FEATURES, TARGET = ns['df'], ns['FEATURES'], ns['TARGET']

part = df[df.split.isin(['valid', 'test'])]
d = xgb.DMatrix(part[FEATURES], enable_categorical=True)
pred = {}
for g in ['tweedie1.2', 'mse']:
    b = xgb.Booster(); b.load_model(str(OUT / 'checkpoints' / f'{MODELS[g]}.json'))
    pred[g] = np.clip(b.predict(d), 0, None)
daily = (part.assign(p12=pred['tweedie1.2'], pmse=pred['mse'], category=part['category'].astype(str))
             .groupby(['category', 'date'], observed=True)[[TARGET, 'p12', 'pmse']].sum().reset_index())
test_start = df.loc[df.split == 'test', 'date'].min()

fig, axes = plt.subplots(2, 1, figsize=(11, 6.8), sharex=True)
for ax, cat in zip(axes, ['food', 'household']):
    s = daily[daily.category == cat]
    ax.plot(s.date, s[TARGET], color=INK2, lw=1.6, label='Actual')
    ax.plot(s.date, s.p12, color=OBJ_COLOR['tweedie1.2'], lw=1.6, label=f"Predicted – {MODELS['tweedie1.2']}")
    ax.plot(s.date, s.pmse, color=OBJ_COLOR['mse'], lw=1.2, ls='--', label=f"Predicted – {MODELS['mse']}")
    ax.axvline(test_start, color=INK2, lw=0.8, ls=':')
    ax.text(test_start, 1.0, '  test →', transform=ax.get_xaxis_transform(), va='top', fontsize=8.5, color=INK2)
    ax.text(s.date.min(), 1.0, 'valid', transform=ax.get_xaxis_transform(), va='top', fontsize=8.5, color=INK2)
    ax.set_ylabel('Units sold / day')
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    title(ax, cat.capitalize())
axes[1].xaxis.set_major_locator(mdates.MonthLocator()); axes[1].xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
fig.suptitle('Daily total sales (all stores): actual vs predicted', x=0.01, ha='left', fontsize=12,
             color=INK, fontweight='bold')
top_legend(fig, axes[0], ncol=3)
save(fig, 'fig_xgb_pred_vs_actual.png', rect=[0, 0, 1, 0.92])
