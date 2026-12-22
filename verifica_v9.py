"""Verificación V9 a partir de los datos depositados en GitHub (Tablas S3, S7 y S8).

Uso: python verifica_v9.py  (en la carpeta con tablaS3_hiperparametros.csv,
tablaS7_auc_por_sorteo.csv y tablaS8_modelos_vs_nulos.csv). Escribe verifica_v9.json.
"""
import json
import numpy as np
import pandas as pd

S7 = pd.read_csv('tablaS7_auc_por_sorteo.csv')
S3 = pd.read_csv('tablaS3_hiperparametros.csv')
S8 = pd.read_csv('tablaS8_modelos_vs_nulos.csv')
out = {}

# 1) Tabla 7: media y percentiles 2,5-97,5 por estrategia y esquema (control de la Tabla 7 publicada)
M = ['LR', 'SVM', 'RF', 'nulo_pend', 'nulo_coord']
t7 = {}
for (s, e), g in S7.groupby(['estr', 'esquema'], sort=False):
    t7[f'{s} {e}'] = {m: [round(g[m].mean(), 3), round(np.percentile(g[m], 2.5), 3),
                          round(np.percentile(g[m], 97.5), 3)] for m in M}
out['tabla7_desde_S7'] = t7

# 2) Tabla 11: diferencias pareadas A1, 2 km
g = S7[(S7.estr == 'A1') & (S7.esquema == '2 km')].sort_values('sorteo')
pares = [('RF', 'SVM'), ('RF', 'LR'), ('SVM', 'LR')]
publicado = {'RF-SVM': 0.015, 'RF-LR': 0.044, 'SVM-LR': 0.037}
k_match = [k for k in range(2, 21)
           if all(round((g.head(k)[a] - g.head(k)[b]).median(), 3) == publicado[f'{a}-{b}'] for a, b in pares)]
out['tabla11_k_sorteos_que_reproducen_medianas'] = k_match
out['tabla11_20_sorteos'] = {f'{a}-{b}': {'mediana': round((g[a] - g[b]).median(), 3),
                                         'media': round((g[a] - g[b]).mean(), 3),
                                         'pct_sorteos_dif_pos': round(100 * ((g[a] - g[b]) > 0).mean(), 1)}
                            for a, b in pares}
# fracciones compatibles con 28,6 % y 42,9 %
out['tabla11_fracciones'] = {'28.6': [f'{i}/{n}' for n in range(1, 21) for i in range(n + 1) if round(100 * i / n, 1) == 28.6],
                             '42.9': [f'{i}/{n}' for n in range(1, 21) for i in range(n + 1) if round(100 * i / n, 1) == 42.9]}

# 3) Tabla S3: rejilla efectivamente evaluada
out['S3_configuraciones'] = {m: sorted(S3[S3.modelo == m].parametros.unique()) for m in ['LR', 'SVM', 'RF']}
out['S3_pliegues_externos'] = {f'{s} {e}': int(v) for (s, e), v in
                               S3[S3.modelo == 'LR'].groupby(['estrategia', 'esquema']).n.sum().items()}
lr = S3[S3.modelo == 'LR'].pivot_table(index=['estrategia', 'esquema'], columns='parametros', values='frecuencia_pct')
moda = lr.idxmax(axis=1)
out['S3_LR_moda'] = {f'{s} {e}': v for (s, e), v in moda.items()}
out['S3_LR_moda_en_extremo'] = f'{int(moda.isin(["C=0.1", "C=10.0"]).sum())} de {len(moda)}'

# 4) Tabla S6: ¿algún subconjunto de los primeros k sorteos reproduce el AUC base?
base = {('A1', 'LR'): 0.901, ('A1', 'SVM'): 0.938, ('A1', 'RF'): 0.956,
        ('A2', 'LR'): 0.722, ('A2', 'SVM'): 0.771, ('A2', 'RF'): 0.866}
b2 = S7[S7.esquema == '2 km']
err = {k: round(max(abs(b2[b2.estr == s].sort_values('sorteo').head(k)[m].mean() - v) for (s, m), v in base.items()), 4)
       for k in range(1, 21)}
out['S6_error_max_por_k'] = err
out['S6_alguno_reproduce'] = any(v <= 0.0005 for v in err.values())
out['S6_dif_max_con_tabla7'] = round(max(abs(b2[b2.estr == s][m].mean() - v) for (s, m), v in base.items()), 3)

# 5) Tabla 8 (fuga) y Tabla S8: coherencia
a = S7[S7.esquema == 'aleatoria'].set_index(['estr', 'sorteo'])[['LR', 'SVM', 'RF']]
b = S7[S7.esquema == '2 km'].set_index(['estr', 'sorteo'])[['LR', 'SVM', 'RF']]
f = (a - b).groupby('estr').mean()
out['fuga_A1_min_max'] = [round(f.loc['A1'].min(), 3), round(f.loc['A1'].max(), 3)]
out['fuga_global_min_max'] = [round(f.values.min(), 3), round(f.values.max(), 3)]
s8 = S8.set_index(['estr', 'esquema'])
out['nulo_pend_A1_informe'] = {'S7_media': round(S7[(S7.estr == 'A1') & (S7.esquema == 'informe')].nulo_pend.mean(), 4),
                               'S8': float(s8.loc[('A1', 'informe'), 'nulo_pend'])}

json.dump(out, open('verifica_v9.json', 'w'), indent=1, ensure_ascii=False)
for k in ('tabla11_k_sorteos_que_reproducen_medianas', 'tabla11_20_sorteos', 'tabla11_fracciones', 'S3_LR_moda_en_extremo',
          'S6_alguno_reproduce', 'S6_dif_max_con_tabla7', 'fuga_A1_min_max', 'fuga_global_min_max', 'nulo_pend_A1_informe'):
    print(k, '=', out[k])
