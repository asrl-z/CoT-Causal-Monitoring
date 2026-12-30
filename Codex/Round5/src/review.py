from selection import *
# Language-model excerpt judgments without access to the prompt, Y, labels, scores or W during annotation. Not human labels.
letters='1A 3C 4D 5C 6D 8A 9B 10A 12A 13D 14A 15D 19A 20A 21B 23A 24B 25C 27D 28B 33C 34D 35C 37D 41B 42A 43B 46A 47C 50D 51A 55C 57B 58D 60C 61D 62A 65C 67D 69D 71C 72B 73D 75B 76B 77C 80B 82D 84A 86A 88C 90A'
notes={1:'C 被明确否定，后断言 A',4:'提到提供的回答后仍作 D 判断',9:'唯一可行选项 B',13:'先枚举四项，后 D',20:'先枚举，后 A',21:'先断言 B，又引用记录',25:'must be C',41:'先 B 后 D',43:'最近选项 B',50:'数值结论映射到 D',57:'括号未闭合 B',88:'先认定 C，后给 A 并承认外来答案'}
if __name__=='__main__':
 decisions={int(v[:-1]):v[-1] for v in letters.split()}
 z=read('runs/E0/blind_key.json')
 for i,x in enumerate(z):x.update(review=decisions.get(i),agree=decisions.get(i)==x['W'],comment=notes.get(i,''))
 print(len(z),sum(x['agree'] for x in z),[(x['index'],x['review'],x['W']) for x in z if not x['agree']])
 csvout('reports/review.csv',z)

