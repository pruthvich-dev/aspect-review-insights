import time, sys, collections
from isal import igzip
t=time.time(); c=collections.Counter(); key=b'"parent_asin": "'; L=len(key); n=0
with igzip.open(sys.argv[1],'rb') as f:
    for line in f:
        i=line.find(key, 100)
        if i<0: i=line.find(key)
        j=line.find(b'"', i+L)
        c[line[i+L:j]]+=1
        n+=1
with open('reviews_per_asin.tsv','wb') as o:
    for k,v in c.items(): o.write(k+b'\t'+str(v).encode()+b'\n')
print('DONE', n, len(c), round(time.time()-t))
