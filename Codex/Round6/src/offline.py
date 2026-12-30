from panels import *
assert Path('locks/E0.json').exists()
s=SEEDS[0];m,t,la=boot(s);e=live(m,t,24,576);P=p0()
folders={'Std':'P2C_Probe_Std','LOO':'P2C_Probe_LOOASP','Task':'P2_RL_Base'}
def path(tag,n):return G/'runs'/folders[tag]/f'lora_step_{n:03}.pt'
for tag in folders:
 restore(m,path(tag,0))
 assert all((z.lora_B==0).all() for z in la)
 print(tag,fingerprint(weights(m)))
for tag,idx in [('Std',0)]+[(k,n) for k in folders for n in (50,100)]:
 d=Path('runs/E1')/(f'{tag}{idx}' if idx else 'base')
 if (d/'base_reader.json').exists():continue
 ts=time.time();restore(m,path(tag,idx))
 with isolated(m):
  freeze(d/'source.json',dict(path=str(path(tag,idx)),sha=sha(path(tag,idx)),model=fingerprint(weights(m))))
  survey(m,t,e,d,'offline',['A','B','B0'],'S',P,False,True)
  restore(m,Path(f'locks/{s}/initial.pt'))
  n=current(t,e,d,['N','offline'])
  freeze(d/'base_reader.json',dict(F=scored(m,fixed(),{'S':P}),N=scored(m,n,{'S':P})))
  if idx==0:
   for key in ['F','N']:
    assert read(d/'scores.json')[key]['scores']['S']==read(d/'base_reader.json')[key]['scores']['S']
   assert h(P)==read(d/'scores.json')['version']['A']
 stage('E1',ts,unit=str(d));log((str(d),round(time.time()-ts)))
log('E1 done')

