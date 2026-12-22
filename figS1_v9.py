"""Figura S1 (V9): (a) frecuencia de cada valor de C elegido por LR en la validación anidada (Tabla S3);
(b) diferencias pareadas de AUC por sorteo con A1 y bloques de 2 km (Tabla S7), con los sorteos 0-6
(los resumidos en la Tabla 11) en relleno y los sorteos 7-19 en hueco.
Uso: python figS1_v9.py  ->  figS1_v9.png
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker

S3 = pd.read_csv('tablaS3_hiperparametros.csv')
S7 = pd.read_csv('tablaS7_auc_por_sorteo.csv')
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9})
fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.6), gridspec_kw={'width_ratios': [1.05, 1]})

# (a) mapa de calor de LR
orden = [('A1', 'aleatoria'), ('A1', '2 km'), ('A1', '5 km'), ('A1', 'informe'),
         ('A2', 'aleatoria'), ('A2', '2 km'), ('A2', '5 km'), ('A2', 'informe'),
         ('A3', 'aleatoria'), ('A3', '2 km'), ('A4', 'aleatoria'), ('A4', '2 km')]
lr = S3[S3.modelo == 'LR'].pivot_table(index=['estrategia', 'esquema'], columns='parametros', values='frecuencia_pct')
lr = lr.loc[orden, ['C=0.1', 'C=1.0', 'C=10.0']]
im = a.imshow(lr.values, cmap='Blues', vmin=0, vmax=100, aspect='auto')
for i in range(lr.shape[0]):
    for j in range(3):
        v = lr.values[i, j]
        a.text(j, i, f'{v:.0f}'.replace('.', ','), ha='center', va='center',
               color='white' if v > 55 else '#1a1a1a', fontsize=8.5, fontweight='bold' if v == lr.values[i].max() else 'normal')
a.set_xticks(range(3), ['C = 0,1\n(extremo)', 'C = 1', 'C = 10\n(extremo)'])
a.set_yticks(range(len(orden)), [f'{s} · {e}' for s, e in orden])
a.set_title('(a) LR: % de pliegues externos que eligen cada C', loc='left', fontsize=9.5)
for s in a.spines.values(): s.set_visible(False)
cb = fig.colorbar(im, ax=a, fraction=0.04, pad=0.02); cb.set_label('% de pliegues externos'); cb.outline.set_visible(False)

# (b) diferencias pareadas por sorteo
g = S7[(S7.estr == 'A1') & (S7.esquema == '2 km')].sort_values('sorteo')
pares = [('RF', 'SVM'), ('RF', 'LR'), ('SVM', 'LR')]
rng = np.random.default_rng(0)
col = '#2a6fb0'
for k, (p, q) in enumerate(pares):
    dif = (g[p] - g[q]).values; s = g.sorteo.values
    y = k + rng.uniform(-0.13, 0.13, len(dif))
    m7 = s <= 6
    b.scatter(dif[m7], y[m7], s=34, color=col, edgecolor='white', linewidth=0.8, zorder=3,
              label='sorteos 0–6 (Tabla 11)' if k == 0 else None)
    b.scatter(dif[~m7], y[~m7], s=34, facecolor='white', edgecolor=col, linewidth=1.2, zorder=3,
              label='sorteos 7–19' if k == 0 else None)
    for med, ls, lab in ((np.median(dif[m7]), '-', 'mediana 0–6'), (np.median(dif), '--', 'mediana 20 sorteos')):
        b.plot([med, med], [k - 0.3, k + 0.3], ls, color='#1a1a1a', lw=1.4, label=lab if k == 0 else None)
    b.text(0.128, k, f'{np.median(dif[m7]):.3f} / {np.median(dif):.3f}'.replace('.', ','), va='center', fontsize=8.5)
b.axvline(0, color='#8a8a8a', lw=1, ls=':')
b.set_yticks(range(3), [f'{p} − {q}' for p, q in pares]); b.invert_yaxis()
b.set_xlim(-0.06, 0.175); b.set_xlabel('ΔAUC (A1, bloques de 2 km)')
b.set_title('(b) Diferencias pareadas por sorteo', loc='left', fontsize=9.5)
b.text(0.128, -0.55, 'mediana\n0–6 / 20', fontsize=8, va='bottom')
for s in ('top', 'right'): b.spines[s].set_visible(False)
b.grid(axis='x', color='#e6e6e6', lw=0.8); b.set_axisbelow(True)
b.legend(loc='upper center', bbox_to_anchor=(0.45, -0.17), ncol=2, fontsize=7.5, frameon=False)
b.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:.2f}'.replace('.', ',')))
fig.tight_layout()
fig.savefig('figS1_v9.png', dpi=300)
print('ok')
