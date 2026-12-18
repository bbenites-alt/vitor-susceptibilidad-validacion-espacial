"""Figuras nuevas de la V7 (Fig. 8 y Fig. 9) a partir de tablaS7_auc_por_sorteo.csv."""
import sys, json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
d = pd.read_csv(sys.argv[1]); res = json.load(open(sys.argv[2])); od = sys.argv[3]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#666666','axes.labelcolor':'#191919','xtick.color':'#666666','ytick.color':'#666666'})
C = {'LR':'#257de0','SVM':'#f47230','RF':'#00b894'}
M = ['LR','SVM','RF']
# ---------- Fig. 8: diferencias frente a los nulos ----------
d['mejor'] = d[M].max(axis=1)
d['dif_pend'] = d.mejor - d.nulo_pend
d['dif_coord'] = d.RF - d.nulo_coord
lab = {'aleatoria':'Aleatoria','2 km':'Bloques 2 km','5 km':'Bloques 5 km','informe':'Por informe'}
keys = [(s,e) for s in ['A1','A2','A3','A4'] for e in ['aleatoria','2 km','5 km','informe'] if ((d.estr==s)&(d.esquema==e)).any()]
fig, axs = plt.subplots(1,2, figsize=(7.2,4.2), sharey=True)
for ax,(col,tit,colr) in zip(axs,[('dif_pend','(a) Mejor modelo − nulo de pendiente','#257de0'),('dif_coord','(b) RF − nulo de coordenadas','#6a4ce2')]):
    for i,(s,e) in enumerate(keys):
        v = d[(d.estr==s)&(d.esquema==e)][col]
        lo,hi = np.percentile(v,[2.5,97.5]); m=v.mean()
        ax.plot([lo,hi],[i,i],color=colr,lw=2,solid_capstyle='round')
        ax.plot(m,i,'o',ms=7,color=colr,mec='white',mew=1.5)
    ax.axvline(0,color='#666666',lw=1,ls='--'); ax.set_title(tit,fontsize=9,loc='left')
    ax.set_xlabel('Δ AUC')
    ax.grid(axis='x',color='#e6e6e6',lw=0.6); ax.set_axisbelow(True)
axs[0].set_yticks(range(len(keys))); axs[0].set_yticklabels([f'{s} · {lab[e]}' for s,e in keys]); axs[0].invert_yaxis()
fig.supxlabel('Media (punto) y percentiles 2,5–97,5 (barra) entre 20 sorteos; a la izquierda de 0, el nulo supera al modelo',fontsize=7.5,color='#666666')
fig.tight_layout(); fig.savefig(f'{od}/fig06_modelos_vs_nulos.png',dpi=300); plt.close(fig)
# ---------- Fig. 9: estrategia frente a algoritmo (2 km) ----------
b = d[d.esquema=='2 km']; S=['A1','A2','A3','A4']
fig = plt.figure(figsize=(7.2,3.6)); gs = fig.add_gridspec(1,2,width_ratios=[1.6,1])
ax = fig.add_subplot(gs[0]); rng=np.random.default_rng(0)
for j,m in enumerate(M):
    xs = np.arange(4)+(j-1)*0.22
    for k,s in enumerate(S):
        v=b[b.estr==s][m]; ax.scatter(xs[k]+rng.uniform(-0.05,0.05,len(v)),v,s=10,color=C[m],alpha=0.35,lw=0)
    mu=[b[b.estr==s][m].mean() for s in S]
    ax.plot(xs,mu,'-o',color=C[m],lw=2,ms=6,mec='white',mew=1.2,label=m)
ax.plot(np.arange(4),[b[b.estr==s].nulo_pend.mean() for s in S],'s--',color='#666666',ms=5,lw=1,label='Nulo de pendiente')
ax.set_xticks(range(4)); ax.set_xticklabels(['A1\ntoda\nel área','A2\nladeras','A3\nladeras\n+ acceso','A4\nentorno']); ax.set_ylabel('AUC fuera de pliegue (bloques 2 km)')
ax.axhline(0.5,color='#999999',lw=0.8,ls=':'); ax.set_ylim(0.45,1.0); ax.legend(frameon=False,fontsize=7.5,loc='lower left',ncol=2)
ax.set_title('(a) AUC por sorteo y estrategia',fontsize=9,loc='left'); ax.grid(axis='y',color='#e6e6e6',lw=0.6); ax.set_axisbelow(True)
ax2 = fig.add_subplot(gs[1]); p=res['particion_varianza_pct']
names=['Estrategia de\npseudoausencias','Sorteo\n(dentro de estrategia)','Algoritmo','Estrategia ×\nalgoritmo','Residuo']
vals=[p['estrategia'],p['sorteo'],p['algoritmo'],p['interaccion'],p['residuo']]
ax2.barh(range(5),vals,color=['#257de0','#84b9f3','#f47230','#f2a600','#cccccc'],height=0.6)
for i,v in enumerate(vals): ax2.text(v+1,i,f'{v:.1f} %',va='center',fontsize=8,color='#191919')
ax2.set_yticks(range(5)); ax2.set_yticklabels(names,fontsize=7.5); ax2.invert_yaxis(); ax2.set_xlim(0,65)
ax2.set_xlabel('% de la suma de cuadrados total'); ax2.set_title('(b) Partición de la varianza',fontsize=9,loc='left')
fig.tight_layout(); fig.savefig(f'{od}/fig07_estrategia_vs_algoritmo.png',dpi=300); plt.close(fig)
print('ok')
