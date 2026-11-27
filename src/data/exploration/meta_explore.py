import gzip, json, sys, collections, time
src = sys.argv[1]
paths = collections.Counter(); ratings = collections.Counter()
n = 0; t0 = time.time()
with gzip.open(src, 'rt') as f, open('meta_slim.tsv', 'w') as out:
    for line in f:
        d = json.loads(line)
        cats = d.get('categories') or []
        rn = d.get('rating_number') or 0
        p = ' > '.join(cats)
        for i in range(1, len(cats) + 1):
            k = ' > '.join(cats[:i]); paths[k] += 1; ratings[k] += rn
        if not cats:
            paths['(none)'] += 1; ratings['(none)'] += rn
        title = (d.get('title') or '').replace('\t', ' ').replace('\n', ' ')
        out.write(f"{d.get('parent_asin')}\t{p}\t{rn}\t{title}\n")
        n += 1
        if n % 200000 == 0:
            print(n, round(time.time() - t0), flush=True)
with open('category_counts.tsv', 'w') as o:
    o.write('category_path\tproducts\trating_number_sum\n')
    for k, v in sorted(paths.items(), key=lambda x: -ratings[x[0]]):
        o.write(f"{k}\t{v}\t{ratings[k]}\n")
print('DONE', n, round(time.time() - t0), flush=True)
