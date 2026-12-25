import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,
                     'pdf.fonttype':42,'axes.labelsize':9,'xtick.labelsize':8})
fig,ax=plt.subplots(figsize=(4.1,2.35))
groups=['All listings','Zero target','Positive target']
values=np.array([.003072,-.001496,.007321])*1000
y=np.array([2,1,0])
ax.axvline(0,color='#707780',lw=.85,ls='--',zorder=0)
ax.errorbar(values[0],2,xerr=[[values[0]-2.414],[3.730-values[0]]],fmt='o',color='#173a59',capsize=3,lw=1.5,ms=5,zorder=3)
ax.scatter(values[1:],y[1:],c=['#aa4b38','#007d78'],marker='D',s=26,zorder=3)
for x,j,v in zip(values,y,values):
    ax.annotate(f'{v:+.3f}',(x,j),xytext=(7 if j!=2 else 0,9 if j==2 else 0),textcoords='offset points',ha='center' if j==2 else 'left',va='bottom' if j==2 else 'center',fontsize=8,color='#333333')
ax.set_yticks(y,groups)
ax.set_xlim(-3.2,10.1)
ax.set_ylim(-.5,2.55)
ax.set_xticks([-3,0,3,6,9])
ax.set_xlabel(r'RMSE without CLIP minus RMSE with CLIP ($\times 10^{-3}$)')
ax.grid(axis='x',color='#e1e4e6',lw=.6)
ax.set_axisbelow(True)
for x in ['top','right','left']: ax.spines[x].set_visible(False)
ax.spines['bottom'].set_color('#c3c7ca')
ax.tick_params(axis='y',length=0,pad=5)
fig.subplots_adjust(left=.27,right=.98,bottom=.24,top=.97)
fig.savefig('figures/avito_rmse_asymmetry.pdf',bbox_inches='tight',pad_inches=.06)
