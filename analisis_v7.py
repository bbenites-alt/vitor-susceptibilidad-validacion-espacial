"""Análisis complementarios V7 a partir de las AUC por sorteo (Tabla S7 = Tabla A8 de la V6)."""
import sys, json, numpy as np, pandas as pd
from scipy import stats
d = pd.read_csv(sys.argv[1]); out = {}
M = ['LR','SVM','RF']
# 1) Fuga = AUC aleatoria - AUC 2 km, por sorteo
a = d[d.esquema=='aleatoria'].set_index(['estr','sorteo'])[M]
b = d[d.esquema=='2 km'].set_index(['estr','sorteo'])[M]
f = (a-b); rel = 100*f/b
fuga = f.groupby('estr').mean().round(3); fuga_rel = rel.groupby('estr').mean().round(1)
out['fuga']=fuga.to_dict(); out['fuga_rel']=fuga_rel.to_dict()
out['fuga_min_max']=[float(f.groupby('estr').mean().values.min()), float(f.groupby('estr').mean().values.max())]
# 2) Partición de la varianza (2 km): estrategia, algoritmo, interacción, sorteo(estrategia), residuo
L = b.reset_index().melt(id_vars=['estr','sorteo'], var_name='alg', value_name='auc')
g = L.auc.mean(); ss_tot = ((L.auc-g)**2).sum()
ss_s = (L.groupby('estr').auc.transform('mean')-g).pow(2).sum()
ss_a = (L.groupby('alg').auc.transform('mean')-g).pow(2).sum()
cell = L.groupby(['estr','alg']).auc.transform('mean')
ss_sa = ((cell - L.groupby('estr').auc.transform('mean') - L.groupby('alg').auc.transform('mean') + g)**2).sum()
ss_d = ((L.groupby(['estr','sorteo']).auc.transform('mean') - L.groupby('estr').auc.transform('mean'))**2).sum()
ss_r = ss_tot-ss_s-ss_a-ss_sa-ss_d
part = {k: round(100*v/ss_tot,1) for k,v in dict(estrategia=ss_s, algoritmo=ss_a, interaccion=ss_sa, sorteo=ss_d, residuo=ss_r).items()}
out['particion_varianza_pct']=part
cm = L.groupby(['estr','alg']).auc.mean().unstack()
out['rango_estrategia']=(cm.max()-cm.min()).round(3).to_dict()
out['rango_algoritmo']=(cm.max(axis=1)-cm.min(axis=1)).round(3).to_dict()
out['razon_rangos_medios']=round(float((cm.max()-cm.min()).mean()/(cm.max(axis=1)-cm.min(axis=1)).mean()),2)
# Friedman por estrategia (orden de algoritmos entre sorteos)
fr={}
for s,gr in b.groupby('estr'):
    st=stats.friedmanchisquare(gr.LR,gr.SVM,gr.RF); fr[s]=dict(chi2=round(st.statistic,2),p=float(f"{st.pvalue:.2g}"))
out['friedman']=fr
# 3) Modelos frente a nulos, por estrategia y esquema
rows=[]
for (s,e),gr in d.groupby(['estr','esquema'],sort=False):
    best = gr[M].max(axis=1)
    w1 = stats.wilcoxon(gr.RF, gr.nulo_coord) ; w2 = stats.wilcoxon(best, gr.nulo_pend)
    rows.append(dict(estr=s, esquema=e, RF=round(gr.RF.mean(),3), mejor=round(best.mean(),3),
        nulo_pend=round(gr.nulo_pend.mean(),3), nulo_coord=round(gr.nulo_coord.mean(),3),
        pct_mejor_gt_pend=round(100*(best>gr.nulo_pend).mean()), p_mejor_vs_pend=float(f"{w2.pvalue:.2g}"),
        pct_coord_gt_RF=round(100*(gr.nulo_coord>gr.RF).mean()), p_RF_vs_coord=float(f"{w1.pvalue:.2g}"),
        pct_LR_lt_05=round(100*(gr.LR<0.5).mean()), pct_SVM_lt_05=round(100*(gr.SVM<0.5).mean())))
nul = pd.DataFrame(rows); nul.to_csv(sys.argv[2]+'/tablaS8_modelos_vs_nulos.csv', index=False)
out['nulos']=rows
# 4) Variograma: mediana de rangos (Tabla A2 de V6)
r = np.array([15.0,10.865,5.0,11.633,4.451,4.070,1.784,11.343]); out['rango_mediana_km']=float(np.median(r)); out['n_rango_le_2km']=int((r<=2).sum())
json.dump(out, open(sys.argv[2]+'/resultados_v7.json','w'), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
