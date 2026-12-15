import json,glob,re,sys,collections
tag=sys.argv[1]; C=collections.defaultdict(lambda:[0,0]); ok=n=0
for f in glob.glob(f'results/{tag}/c_*.json'):
    r=json.load(open(f)); h=r.get('hands',{}); n+=1; ok+=r['success']
    for l in r['log']:
        m=re.match(r'(red1|red2|green) try 1: (True|False)',l[2]) if l[1]=='pick' else None
        if m: side='left' if h.get('left')==m.group(1) else 'right'; C[side][0]+=m.group(2)=='True'; C[side][1]+=1
print(tag,"runs delivered",f"{ok}/{n}",{k:f"{v[0]}/{v[1]} first try" for k,v in C.items()})
