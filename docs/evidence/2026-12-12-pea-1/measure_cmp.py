import json
a=json.load(open("present.json"));b=json.load(open("absent.json"))
a2=json.load(open("present2.json"));b2=json.load(open("absent2.json"))
print("rerun stable:", a["scores"]==a2["scores"], b["scores"]==b2["scores"])
n=0;mx=0
for k in a["scores"]:
    x,y=float(a["scores"][k]),float(b["scores"][k]); d=x-y; n+=d!=0; mx=max(mx,abs(d))
    print(f"| {k} | {a['scores'][k]} | {b['scores'][k]} | {d:+.3e} | {abs(d)/abs(x) if x else 0:.1e} |")
print("differing:",n,"max abs diff:",mx)
