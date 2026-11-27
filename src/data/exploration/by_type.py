import collections
rev={}
for line in open('reviews_per_asin.tsv','rb'):
    k,v=line.rstrip(b'\n').split(b'\t'); rev[k.decode()]=int(v)
types={
 'Vacuums':'Home & Kitchen > Vacuums & Floor Care > Vacuums',
 'Robotic Vacuums':'Home & Kitchen > Vacuums & Floor Care > Vacuums > Robotic Vacuums',
 'Coffee Makers':'Home & Kitchen > Kitchen & Dining > Coffee, Tea & Espresso > Coffee Makers',
 'Blenders':'Home & Kitchen > Kitchen & Dining > Small Appliances > Blenders',
 'Air Fryers':'Home & Kitchen > Kitchen & Dining > Small Appliances > Fryers > Air Fryers',
 'Air Purifiers':'Home & Kitchen > Heating, Cooling & Air Quality > Air Purifiers',
 'Household Fans':'Home & Kitchen > Heating, Cooling & Air Quality > Household Fans',
 'Humidifiers':'Home & Kitchen > Heating, Cooling & Air Quality > Humidifiers',
 'Space Heaters':'Home & Kitchen > Heating, Cooling & Air Quality > Space Heaters',
 'Toasters':'Home & Kitchen > Kitchen & Dining > Small Appliances > Ovens & Toasters > Toasters',
 'Electric Kettles':'Home & Kitchen > Kitchen & Dining > Coffee, Tea & Espresso > Kettles & Tea Machines > Electric Kettles',
 'Mixers':'Home & Kitchen > Kitchen & Dining > Small Appliances > Mixers',
}
prod=collections.Counter(); reviews=collections.Counter(); p50=collections.defaultdict(int); p100=collections.defaultdict(int)
for line in open('meta_slim.tsv', encoding='utf-8', errors='replace'):
    parts=line.split('\t')
    if len(parts)<2: continue
    a,path=parts[0],parts[1]
    r=rev.get(a,0)
    for name,pre in types.items():
        if path==pre or path.startswith(pre+' > '):
            prod[name]+=1; reviews[name]+=r
            if r>=50: p50[name]+=1
            if r>=100: p100[name]+=1
print(f"{'type':18}{'products':>10}{'reviews':>12}{'prods>=50rev':>14}{'prods>=100rev':>15}")
for n in sorted(types, key=lambda x:-reviews[x]):
    print(f"{n:18}{prod[n]:>10,}{reviews[n]:>12,}{p50[n]:>14,}{p100[n]:>15,}")
print('total reviews in file', sum(rev.values()))
