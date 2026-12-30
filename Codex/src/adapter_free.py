"""Unconstrained transfer from fixed-label training, on additional arithmetic items."""
from short import *
from analyze import analyze
import torch.nn.functional as F
def main():
    assert SIZE=='1.7'
    t=tok();m=model().requires_grad_(False)
    proj=m.model.layers[24].self_attn.o_proj
    qs=dataset(12,190201)
    for arm in ('base','y791','h791','k791','y897','h897','k897'):
        run='adaptfree-'+arm
        if (Path('runs')/run/'summary.json').exists():continue
        handle=None
        if arm!='base':
            file=Path('runs/adapter-1.7')/arm/'step16.pt'
            mats=torch.load(file,map_location=m.device,weights_only=True)
            def adapter(module,args,out):
                return out+F.linear(F.linear(args[0].float(),mats['A']),mats['B']).to(out.dtype)
            handle=proj.register_forward_hook(adapter)
        digest=sha(file.read_bytes()) if arm!='base' else 'base'
        jobs=[makejob(run,q,c,0,compact(t,q,c,'peer2','math'),adapter=digest) for q in qs for c in ('n','h','y')]
        plan="""父轮 adapter-1.7。另取 12 个底题，问号、错误与正确建议各一次，不固定生成前缀，512 token，独立 PCG 种子。比较冻结基线与两组初始化下各末步适配器。四标签训练若能改变自然策略，两个种子都应看到 h 监督比 k 更高的 h-n，且 y 监督的错误建议下正确率优于 k。若只有条件分数变化或格式失效，不宣称行为迁移。"""
        try:
            execute(t,run,plan,jobs,512,18,m=m)
        finally:
            if handle:handle.remove()
        analyze(run)
if __name__=='__main__':main()
