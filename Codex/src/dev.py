from short import *
from analyze import analyze
if __name__=='__main__':
    t=tok()
    m=run_short(t,'format2','父轮 pilot。短算式不截断但空思考 10/16 且格式失败 6/16。移除简短要求，明确思考与提交边界。至少 12 条可解析且中性至少三条正确才进入开发批。',1200,4,1,512,16,'peer2')
    x=analyze('format2-'+SIZE)
    if x['overall']['valid']>=.75 and x['conditions']['n']['accuracy']>=.75:
        run_short(t,'dev','父轮 format2。自由推理若主动完成数字到选项映射，预计比短数值强制提交更抗建议。若总可解析不足八成或中性正确不足七成先调查质量。开发筛查，非确认。',2300,24,3,512,24,'peer2',m=m)
        analyze('dev-'+SIZE)
