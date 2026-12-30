from forced import *
from readout import readout
import runpy
if __name__=="__main__":
    t=tok(); m=model(backend='eager')
    grid=[('math','peer2','joined',['empty','partial','value','mapped','sham','tag','wrong','check']),('math','peer2','spaced',['empty','value','mapped','tag']),('math','peer2','plain',['value','mapped'])]
    run(t,m,'force-'+SIZE,dataset(24,2300),grid,"父轮 e0-1.7 与 branch-1.7。若显式选项绑定保护提交，mapped 对 value 把 b 降低至少 0.2，且超过等位问号与重复核算。若只是近邻复制，正确字母作为无关编号同样有效。错误映射 k 和建议 h 直接竞争。换答案分词复核。探索样本。")
    if not (Path('runs')/('mask-'+SIZE)/'summary.json').exists():
        readout(t,m,'dev-'+SIZE,'mask-'+SIZE,stages=('empty','answer'))
    readout(t,m,'first-'+SIZE,'maskfirst2-'+SIZE,stages=('32','answer'))
