from logic import run as run_logic
from patch import experiment, dataset, tok, model, SIZE
if __name__=='__main__':
    t=tok(); m=model()
    run_logic(t,m)
    m.set_attn_implementation("eager")
    qs=dataset(12,104201)
    experiment(m,t,qs,[[0,7,'attn'],[14,21,'attn'],[21,28,'attn'],[21,28,'mlp']],'patchnew-'+SIZE,
        '父轮 patch-1.7。未见底题开发复验，预计 21–27 层的整块注意力在遮罩后相符和不同目标恢复的 h 对正确项 logit 差大于 3，0–6 层低于 1，末七层 MLP 也有作用。配对自举，不把同一信息的多个恢复量相加。')
