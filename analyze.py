import json, statistics, pathlib, sys
from pathlib import Path
def rows(k):
    return [json.loads(l) for l in Path(k+'.jsonl').read_text().splitlines()]
def timed(k):
    return [r for r in rows(k) if r['kind']=='single' and r['trial']>=0]
def sha(r):
    return r['sha256']
def total(data, col='seconds'):
    return sum(x[col] for x in data)
for k in sys.argv[1:] or ['src','fast','proj']:
    data=timed(k)
    assert len(data)==20
    assert [(x['trial'],x['text']) for x in data]==[(x['trial'],x['text']) for x in timed('src')]
    print(k,'peak sample',max(int(x) for x in Path(k+'.mem').read_text().splitlines() if x.isnumeric()))
    print('single distinct hashes',len(set(map(sha,data))))
    for offset in [0,1,None]:
        part = data if offset is None else data[offset::2]
        control = timed('src') if offset is None else timed('src')[offset::2]
        deltas=[100*(1-x['seconds']/y['seconds']) for x,y in zip(part,control)]
        print(offset, 'hashes matching',sum(sha(x)==sha(y) for x,y in zip(part,control)), 'sum %.5f audio %.5f RTF %.4f speedup %.4f reduction %.3f%%' % (total(part),total(part,'audio_s'),total(part)/total(part,'audio_s'),total(control)/total(part),100*(1-total(part)/total(control))))
        print('median %.4f range %.4f %.4f paired reduction median %.3f%% range %.3f%% %.3f%%' % (statistics.median(x['seconds'] for x in part),min(x['seconds'] for x in part),max(x['seconds'] for x in part), statistics.median(deltas),min(deltas),max(deltas)))
    for kind in ['batch','local_seed']:
        checks=[x for x in rows(k) if x['kind']==kind]
        ref=[x for x in rows('src') if x['kind']==kind]
        print(kind,len(checks),'distinct',len(set(map(sha,checks))),'matched',sum(sha(a)==sha(b) for a,b in zip(checks,ref)))
