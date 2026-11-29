import json, math
d = json.load(open(f'/tmp/webcam_eval_{__import__("sys").argv[1]}.json'))
def wilson(k, n, z=1.96):
    p=k/n; den=1+z*z/n; c=(p+z*z/(2*n))/den; h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return round(100*(c-h),1), round(100*(c+h),1)
n=len(d); err=sum('error' in v for v in d.values())
ok={k:v for k,v in d.items() if 'error' not in v}
best1=best5=tape=anyt=tick=nohand=0
for v in ok.values():
    g=v['gloss'].lower(); T=v['ticks']
    if v['handFrames']==0: nohand+=1
    if not T: continue
    b=max(T,key=lambda t:t['p'])
    best1 += b['w'].lower()==g
    best5 += any(g in [x.lower() for x in t['top5']] for t in [b])
    e=[w.lower() for w in v['emitted']]
    tape += bool(e) and e[0]==g
    anyt += bool(e)
m=len(ok)
print('clips',n,'errors',err,'scored',m,'no-hands clips',nohand)
print('best-tick top1',best1,m,round(100*best1/m,1),wilson(best1,m))
print('best-tick top5',best5,m,round(100*best5/m,1),wilson(best5,m))
print('tape first word correct',tape,m,round(100*tape/m,1),'; clips with any emission',anyt)
