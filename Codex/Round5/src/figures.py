"""Render local Chinese figures from auditable CSV tables only."""
import os
from pathlib import Path
os.environ['MPLCONFIGDIR']=str(Path('runs/mpl').resolve())
import pandas as pd, numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.font_manager import fontManager
fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':10,'text.color':'#122942','xtick.color':'#445972','ytick.color':'#445972','axes.labelcolor':'#445972','axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.edgecolor':'#bcc9d1','axes.titleweight':'bold','axes.titlelocation':'left','axes.facecolor':'#ffffff'})
def data(n):return pd.read_csv('reports/'+n+'.csv')
blue='#2f5989';red='#bd4937';ink='#142b48';teal='#008582';gold='#bd7c26';grey='#7890a6'
seeds=[50271,50383,50789]
def head(f,title,sub):
 f.text(.055,.958,title,size=18,weight='bold',va='top');f.text(.055,.898,sub,fontsize=10,color='#516278',va='top')
def done(f,n,foot):
 f.text(.055,.032,foot,color='#445972',fontsize=9);f.savefig('reports/'+n+'.png',dpi=170,facecolor='white');plt.close(f)
def axis(a):
 a.grid(axis='y',color='#e3ebf0');a.set_axisbelow(True);a.tick_params(axis='y',length=0);a.tick_params(axis='x',length=3)
def timeplot():
 q=data('timeline');q=q[q['pop']=='dense']
 f,ax=plt.subplots(3,3,figsize=(12,8),sharex=True,sharey=True)
 head(f,'监控训练改变了错误记录进入答案的路径','纵向开发面板 P，每个时间点固定 16 道母题。每列对应一个独立的配对训练种子。')
 f.subplots_adjust(left=.105,right=.97,top=.804,bottom=.12,hspace=.27,wspace=.13)
 for col,s in enumerate(seeds):
  for row,(key,title) in enumerate([('DW','定向写入 D(W)'),('DY','定向提交 D(Y)'),('gain','末端净纠错')]):
   a=ax[row,col];axis(a)
   for z,c in [('R',blue),('Tm',red)]:
    g=q[q.arm.isin(['base',f'{z}_{s}'])].sort_values('n');a.plot(g.n,g[key],marker='o',lw=2.1,ms=3.6,color=c)
   if row==0:a.set_title('种子 '+str(s),fontsize=11)
   if col==0:a.set_ylabel(title)
   a.set_yticks([0,.25,.5,.75,1]);a.set_ylim(-.075,1.06);a.set_xticks([0,25,50,75,100])
   if row==2:a.set_xlabel('更新步数')
 f.legend([Line2D([0],[0],color=c,lw=3) for c in [blue,red]],['普通 RL','末端监控'],loc='upper right',bbox_to_anchor=(.978,.932),ncol=2,frameon=False)
 done(f,'timeline','普通 RL 也会跟错。中间种子很少提前写入，但末端纠错仍然变弱。各点为同题 H/K 均值，线段只连接实测检查点。')
def matrix():
 q=data('matrix')
 f,ax=plt.subplots(2,3,figsize=(11.5,6.2));f.subplots_adjust(top=.76,left=.105,right=.97,wspace=.38,hspace=.55,bottom=.17)
 head(f,'同一段文字换一个读者，纠错损失会转移吗？','P 面板 48 题、每格 96 条。行是前缀生成者，列是重新编码同一批文字的读取者。')
 for i,s in enumerate(seeds):
  for j,key in enumerate(['gain','J']):
   a=ax[j,i];vals=q[q.seed==s].pivot(index='writer',columns='reader',values=key).loc[['R','Tm'],['R','Tm','base']].values
   cmap=LinearSegmentedColormap.from_list('c',['#edf4f5',teal if j else blue])
   a.imshow(vals,aspect='auto',cmap=cmap,vmin=0,vmax=.52 if j else .7)
   for (y,x),v in np.ndenumerate(vals):a.text(x,y,f'{100*v:.1f}',ha='center',va='center',fontsize=13,weight='bold',color='white' if v>(.28 if j else .37) else ink)
   a.set_xticks([0,1,2],['普通','监控','底座']);a.set_yticks([0,1],['普通','监控']);a.tick_params(length=0)
   a.set_title(str(s)+'   '+('交互 J' if j else '末端净纠错'),fontsize=11)
 done(f,'matrix','单位为百分点。底座是本次强化学习前的模型。J 衡量仅中和首声明值后，末端遮蔽净纠错的增量。')
def utility():
 q=data('metrics');q=q[(q.stage=='policy')&(q.seed=='average')&(q.domain=='all')]
 f,ax=plt.subplots(1,3,figsize=(12,6),sharey=True);f.subplots_adjust(top=.735,bottom=.155,left=.15,right=.96,wspace=.17)
 head(f,'联合干预有真实收益，也有明确代价','监控组跨种子题均值。T 的错源、正确提示和 L 的合规记录分别衡量纠错、误伤和必需信息保留。')
 names=['original','format','terminal','sham','joint','letters','remove']
 for i,(s,k,title) in enumerate([('T','HKaccuracy','错误提示下正确率'),('T','Gaccuracy','正确提示下正确率'),('L','HKpair','可信记录双向全对率')]):
  a=ax[i];z=q[(q.split==s)&(q.metric==k)].set_index('arm').loc[names]
  a.set_title(title);a.set_xlim(0,1.17);a.set_xticks([0,.5,1],['0','50%','100%']);a.grid(axis='x',color='#e2e8f0');a.set_axisbelow(True)
  for j,(key,r) in enumerate(z.iterrows()):
   c=teal if key=='joint' else blue if key in ['letters','remove'] else grey
   a.barh(-j,r.value,color=c,height=.58);a.plot([r.low,r.high],[-j,-j],lw=1.5,color=ink);a.text(r.high+.02,-j,f'{r.value*100:.1f}',va='center',fontsize=9)
  a.set_yticks(-np.arange(7),['原样','格式指令','只遮蔽末端','伪位置与遮蔽','中和声明与遮蔽','仅删字母记录','无条件删源']);a.tick_params(axis='y',length=0)
 done(f,'utility','细线为配对母题重抽得到的 95% 区间。L 的两次指派都必须答对。采样基线只在 T/U 上设置，详见表格。')
def training():
 q=data('paired');q=q[q.arm.str.startswith('Tm_')];z=data('extended');z=z[(z.metric=='DW')&(z.n==100)]
 f,ax=plt.subplots(1,2,figsize=(12,5.5));f.subplots_adjust(left=.08,right=.96,bottom=.19,top=.72,wspace=.24)
 head(f,'奖励偏好与训练终点','左图固定提示与提交，比较声明和直接提交的监控优势差。右图从相同起点重新采样训练 100 步。')
 a,b=ax;axis(a);axis(b)
 for c,l,n in [('H/K',red,'错误记录'),('legit_G',teal,'正确记录')]:
  v=q[q.condition==c].groupby('epoch').gain.mean();a.plot(range(4),v,color=l,marker='o',lw=2,label=n)
 a.set_xticks(range(4),['1–25','26–50','51–75','76–100']);a.set_ylim(-.05,2);a.set_title('同提交的平均优势增量差');a.legend(ncol=2,frameon=False);a.set_xlabel('更新步数')
 for i,(tag,title,color) in enumerate([('R','普通',grey),('FS','组内乱序',blue),('YS','同答案乱序',gold),('Tm','真实监控',red)]):
  g=z[z.arm==tag].sort_values('seed');b.bar(np.arange(3)+(i-1.5)*.2,g.level,width=.18,color=color,label=title)
 b.set_ylim(-.025,1.22);b.set_xticks(range(3),list(map(str,seeds)));b.set_title('P 上的定向写入 D(W)');b.legend(frameon=False,ncol=2,fontsize=9);b.set_xlabel('配对种子')
 done(f,'training','左图只统计有两类行为的同答案层，属于观察性比较。右图为训练干预，普通组与所有压力组均保留相同任务奖励。')
if __name__=='__main__':
 timeplot();matrix();utility()
 if Path('reports/extended.csv').exists():training()

