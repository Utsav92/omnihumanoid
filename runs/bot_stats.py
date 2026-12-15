import json,glob,sys
tag=sys.argv[1]; ok=n=0; b=0
for f in glob.glob(f'results/{tag}/c_*.json'):
    r=json.load(open(f)); n+=1; ok+=r['success']; b+=bool(r['delivered'].get('bottle'))
print(tag,f"both delivered {ok}/{n}; bottle standing {b}/{n}")
