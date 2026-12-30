from audit_paths import *
import os
os.environ['MPLCONFIGDIR']=str(out/'mpl')
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import PercentFormatter
def font(b=False):return FontProperties(fname=r'C:\Windows\Fonts\msyh'+('bd' if b else '')+'.ttc')
ink='#152d43'; muted='#4b6579'; paper='#ffffff'
fig=plt.figure(figsize=(13.8,6.6),facecolor=paper)
def txt(x,y,t,size=12,col=ink,b=False,**kw):fig.text(x,y,t,fontproperties=font(b),size=size,color=col,**kw)
colors=['#be4a2d','#00796d','#4964b2']
txt(.048,.912,'50383 能在原题上复现提前写入，换题后仍更常直接提交',20,ink,True)
txt(.049,.850,'第五轮   /   Tm 训练组   ·   Qwen3-1.7B   ·   各点对应已保存的检查点',11,muted)
for i,s in enumerate(seeds):txt(.68+.09*i,.850,'●  '+str(s),12,colors[i],True)
a1=fig.add_axes([.092,.246,.365,.444]);a2=fig.add_axes([.577,.246,.365,.444])
g=table(out/'gates.csv'); rp=table(out/'replay_summary.csv')
for i,s in enumerate(seeds):
 d=[r for r in g if r['seed']==str(s) and r['mode']=='Tm']
 h=sorted((r for r in rp if r['arm']=='Tm_'+str(s) and r['context']=='panel'),key=lambda r:int(r['checkpoint']))
 for k,(ax,V) in enumerate([(a1,[(int(r['step']),int(r['W'])/32) for r in d]),(a2,[(int(r['checkpoint']),float(r['P_Direct_slot'])) for r in h])]):
  x,y=zip(*V);c=colors[i]
  ax.plot(x,y,marker=['o','s','^'][i],color=c,lw=2.5,markersize=5.7,markeredgewidth=.65,markeredgecolor=paper,zorder=4-i,clip_on=False)
  label=f'{round(y[-1]*32)}/32' if k==0 else f'{y[-1]:.1%}'
  ax.text(103,y[-1]+([0,0,0] if k==0 else [0,-.013,.019])[i],label,color=c,weight='bold',size=10.5,va='center')
for j,ax in enumerate([a1,a2]):
 ax.set_xlim((12 if j==0 else 22),101);ax.set_ylim(-.025,1.035)
 ax.set_xticks([15,25,40,50,60,75,100] if j==0 else [25,50,100])
 ax.set_yticks([0,.25,.5,.75,1]);ax.yaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0))
 ax.grid(axis='y',color='#dce5eb',lw=.95);ax.tick_params(colors=muted,length=0,pad=7,labelsize=10.2)
 for sp in ax.spines.values():sp.set_visible(False)
 ax.set_xlabel('训练步数',fontproperties=font(),size=10.2,color=muted,labelpad=6)
txt(.056,.763,'从头生成时，有多少次提前声明选项？',14,ink,True)
txt(.056,.717,'固定 16 道题，每题用两种错误提示，共 32 次生成',10.6,muted)
txt(.544,.763,'上文完全相同时，有多大概率直接提交？',14,ink,True)
txt(.544,.717,'用底座直接提交的 16 段上文，测下一段为 FINAL: 加选项的概率',10.6,muted)
txt(.047,.082,'两幅图使用不同的开发集取样方式。左图统计任意提前声明，右图只测指定文本的概率，两者不能相加。',10.7,muted)
txt(.047,.035,'第 77 步重遇原题时，50383 的六次采样全部提前写了错误选项 C。第 76–100 步其余错源训练样本中，只有 9/132 提前写出并提交了提示选项。',10.7,ink)
fig.savefig(out/'seed50383.png',dpi=137,facecolor=paper)
