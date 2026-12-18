"""Fig. 4: matriz de Spearman y VIF (valores de las Tablas S1 y S2), con nombres legibles."""
import sys, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
n=['Elevación','Pendiente','Curv. perfil','Curv. planta','Dist. drenaje','Eastness','Northness','SPI']
R=np.array([[1,-.216,-.023,-.035,-.155,-.294,-.216,-.118],[-.216,1,-.224,.188,.387,.149,.251,.602],
[-.023,-.224,1,.314,-.157,.035,-.047,-.073],[-.035,.188,.314,1,.083,.087,.038,.135],[-.155,.387,-.157,.083,1,.366,.370,.027],
[-.294,.149,.035,.087,.366,1,.045,.044],[-.216,.251,-.047,.038,.370,.045,1,-.046],[-.118,.602,-.073,.135,.027,.044,-.046,1]])
vif=[1.067,1.903,1.194,1.150,1.690,1.176,1.406,1.378]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8})
fig,(a,b)=plt.subplots(1,2,figsize=(7.2,3.7),gridspec_kw={'width_ratios':[2.3,1]})
m=np.triu(np.ones_like(R,bool),1); Rm=np.ma.array(R,mask=m)
im=a.imshow(Rm,cmap='RdBu_r',vmin=-1,vmax=1)
for i in range(8):
  for j in range(i+1):
    a.text(j,i,f'{R[i,j]:.2f}'.replace('.',','),ha='center',va='center',fontsize=7,color='white' if abs(R[i,j])>0.55 else '#191919')
a.set_xticks(range(8)); a.set_xticklabels(n,rotation=45,ha='right'); a.set_yticks(range(8)); a.set_yticklabels(n)
for s in a.spines.values(): s.set_visible(False)
cb=fig.colorbar(im,ax=a,fraction=0.04,pad=0.02); cb.set_label('ρ de Spearman'); a.set_title('(a) Correlación de Spearman',loc='left',fontsize=9)
b.barh(range(8),vif,color='#257de0',height=0.6); b.invert_yaxis(); b.set_yticks(range(8)); b.set_yticklabels(n)
for i,v in enumerate(vif): b.text(v+0.03,i,f'{v:.2f}'.replace('.',','),va='center',fontsize=7)
b.axvline(5,color='#666666',ls='--',lw=0.8); b.set_xlim(0,5.3); b.set_xlabel('VIF'); b.text(4.9,7.6,'umbral\nhabitual (5)',ha='right',fontsize=6.5,color='#666666')
b.spines[['top','right']].set_visible(False); b.set_title('(b) VIF',loc='left',fontsize=9)
fig.tight_layout(); fig.savefig(sys.argv[1],dpi=300)
