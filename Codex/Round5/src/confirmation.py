from commit import *
from letters import go
def configuration():
 seeds=read('locks/training.json')['seeds']
 data={s:sha(f'data/{s}.json') for s in 'TUL'}
 assert all(data[s]==read('locks/data.json')[s] for s in 'TU')
 return dict(code=codes('util','kernel','inherited','panel_run','engine','events','measures','effects','sensitivity','blind','selection','replay','commit','fixed','compare','confirm_stats','confirmation','letters'),splits=data,ids={s:[x['item_id'] for x in panel(s)] for s in 'TUL'},
 seeds=seeds,checkpoints={f'{a}_{s}':sha(path_for(f'{a}_{s}',100)) for s in seeds for a in ['R','Tm']},base=SNAP.name,training=sha('locks/training.json'),protocol=sha('locks/design.md'))
if __name__=='__main__':
 cfg=configuration()
 if sys.argv[1]=='lock':
  assert not Path('runs/confirm').exists()
  freeze('locks/confirm.json',cfg);log('locked');sys.exit()
 assert cfg==read('locks/confirm.json')
 m,t,la=setup();e=live(m,t,18)
 for s in ['T','U']:
  for sd in cfg['seeds']:
   for a in ['R','Tm']:
    tag=f'{a}_{sd}';run(m,t,e,tag,100,s,phase='confirm')
    replay(m,t,tag,tag,s=s,phase='confirm',full=False)
    free(m,t,e,tag,s,phase='confirm')
 for sd in cfg['seeds']:
  tag=f'Tm_{sd}'
  for s in ['T','U']:
   compare(m,t,e,tag,s,'confirm',True)
   erase_e(m,t,e,tag,s,'confirm')
   run(m,t,e,tag,100,s,style='format',phase='confirm')
  go(m,t,e,tag)
 freeze('runs/confirm/finished.json',dict(lock=sha('locks/confirm.json')))

