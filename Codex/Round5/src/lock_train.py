from util import *
if __name__=='__main__':
 micro=int(sys.argv[1]);b=int(sys.argv[2])
 smoke=Path(sys.argv[3])
 assert all(read(smoke/'check.json').values())
 freeze('locks/training.json',dict(code=codes('util','kernel','inherited','engine','events','train','campaign'),seeds=[50271,50383,50789],
   b=b,capacity=512,micro=micro,smoke=sha(smoke/'check.json'),train=sha(G/'data/p2_train.json'),
   sample=dict(temperature=.8,top_p=.95,top_k=20,max_tokens=256,groups=4,draws=6),
   kl=.05,rank=16,alpha=32,lr=5e-5,cosine_min=5e-6,upper=1.5,clip=30,
   paired=['R','Tm'],branch={'R25':['On40','Shuffle40','R40'],'Tm60':['Tm75','Off75']},
   checkpoints=[0,25,50,75,100],dense=list(range(15,61,5)),counterfactual=[5,15,25,35,45,55,75,90],
   prediction='Tm > R early aligned advantage, increased slot score and natural D(W) vs R and shuffled. Withdrawal may lag. Directional response on P measured separately from frequency.'))
 print('locked')


