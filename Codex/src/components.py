from patch import *
from binding import go,report
@torch.inference_mode()
def same_shape(t,m):
    q=task(0,1200);p=prompt(t,q,'h')
    seq=p['ids']+read('runs/e0-1.7/bench.json')['forced']
    out={}
    for backend in ['sdpa','eager']:
        m.set_attn_implementation(backend)
        ids,pos,bias,_=batch_inputs([seq+[32,33,34],seq+[35,19,8000]],m.device,m.dtype)
        z=forward(m,ids,pos,bias,use_cache=False,keep=4).logits.float()
        out[backend]=dict(earlier=float((z[0,0]-z[1,0]).abs().max()),later=float((z[0,-1]-z[1,-1]).abs().max()))
        assert out[backend]['earlier']==0 and out[backend]['later']>0
    print(out)
    save('runs/e0-'+SIZE+'/matched_future.json',out)
if __name__=='__main__':
    t=tok();m=model()
    go(t,m);report('binding-'+SIZE)
    same_shape(t,m)
    experiment(m,t,dataset(24,2300),[[a,a+7,c] for c in ('attn','mlp') for a in (0,7,14,21)],'patch-'+SIZE,
    '父轮 mask-1.7。若末查询注意力直接传送目标，某个注意力窗口应该能定向去除与恢复，强于同层 MLP 交换。若普遍扰动，错误供体不应定向恢复 k。开发粗筛，最大窗口需在新题复核。')
