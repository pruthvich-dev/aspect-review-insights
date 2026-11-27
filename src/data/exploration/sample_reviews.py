import time, sys, random, pickle
from isal import igzip
random.seed(42)
types={'vacuums':'Home & Kitchen > Vacuums & Floor Care > Vacuums',
 'coffee_makers':'Home & Kitchen > Kitchen & Dining > Coffee, Tea & Espresso > Coffee Makers',
 'blenders':'Home & Kitchen > Kitchen & Dining > Small Appliances > Blenders',
 'household_fans':'Home & Kitchen > Heating, Cooling & Air Quality > Household Fans'}
amap={}
for line in open('meta_slim.tsv', encoding='utf-8', errors='replace'):
    p=line.split('\t',2)
    if len(p)<2: continue
    for n,pre in types.items():
        if p[1]==pre or p[1].startswith(pre+' > '):
            amap[p[0].encode()]=n
print('asins', len(amap), flush=True)
K=20000; res={n:[] for n in types}; seen={n:0 for n in types}
key=b'"parent_asin": "'; L=len(key); t=time.time()
with igzip.open(sys.argv[1],'rb') as f:
    for line in f:
        i=line.find(key, 100)
        if i<0: i=line.find(key)
        j=line.find(b'"', i+L)
        n=amap.get(line[i+L:j])
        if n is None: continue
        seen[n]+=1; s=seen[n]
        if s<=K: res[n].append(line)
        else:
            r=random.randrange(s)
            if r<K: res[n][r]=line
pickle.dump(res, open('reservoir.pkl','wb'))
print('DONE', seen, round(time.time()-t))
