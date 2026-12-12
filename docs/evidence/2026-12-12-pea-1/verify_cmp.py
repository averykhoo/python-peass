import json
L=lambda n:json.load(open(n))
p,p2,a,a2=[L(x+".json") for x in("present","present2","absent","absent2")]
ks=[k for k in p if k!="_meta"]
print("present det:",all(p[k]==p2[k] for k in ks),"absent det:",all(a[k]==a2[k] for k in ks))
for k in ks: print(k,p[k],a[k],"%+.3e"%(float(p[k])-float(a[k])))
