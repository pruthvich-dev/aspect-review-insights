import pickle, json, csv, hashlib, os, sys, time
from isal import igzip
res=pickle.load(open('reservoir.pkl','rb'))
out=os.path.expanduser('~/mnt/data exploration/raw_sample'); os.makedirs(out, exist_ok=True)
cols=['review_id','user_id','parent_asin','product_type','rating','title','text','helpful_vote','verified_purchase','timestamp']
need={}
for t,lines in res.items():
    rows=[]
    for l in lines:
        d=json.loads(l)
        rid=hashlib.sha1(f"{d['user_id']}|{d['parent_asin']}|{d['timestamp']}".encode()).hexdigest()[:16]
        rows.append([rid,d['user_id'],d['parent_asin'],t,d['rating'],d.get('title',''),d.get('text',''),d.get('helpful_vote',0),d.get('verified_purchase',''),d['timestamp']])
        need[d['parent_asin']]=t
    rows.sort(key=lambda r:r[0])
    with open(f'{out}/reviews_{t}.csv','w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(cols); w.writerows(rows)
    print(t, len(rows), flush=True)
pcols=['parent_asin','product_title','product_type','store','price','average_rating','rating_number']
key=b'"parent_asin": "'; prods=[]; t0=time.time()
with igzip.open(sys.argv[1],'rb') as f:
    for line in f:
        i=line.rfind(key)
        j=line.find(b'"', i+len(key))
        a=line[i+len(key):j].decode()
        if a in need:
            d=json.loads(line)
            prods.append([a,d.get('title',''),need[a],d.get('store',''),d.get('price',''),d.get('average_rating',''),d.get('rating_number','')])
with open(f'{out}/products.csv','w',newline='',encoding='utf-8') as f:
    w=csv.writer(f); w.writerow(pcols); w.writerows(sorted(prods))
print('products', len(prods), 'of', len(need), round(time.time()-t0))
