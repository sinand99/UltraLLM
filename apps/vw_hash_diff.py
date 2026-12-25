import re,glob,os
log=max(glob.glob('logs/fnx_fwd_*.log'),key=os.path.getmtime)
groups={}
for ln in open(log,errors='ignore'):
    m=re.search(r'(\d\d:\d\d:\d\d\.\d\d\d).*vw hash pos=(\d+) L=(\d+) row=(\d+) a=([0-9a-f]+) m=([0-9a-f]+)',ln)
    if m:
        ts=m.group(1); groups.setdefault(ts,[]).append(('L',int(m.group(3)),int(m.group(4)),m.group(6)))
        continue
    m=re.search(r'(\d\d:\d\d:\d\d\.\d\d\d).*vw ghash pos=(\d+) g=(\d+) reg=(\d+) row=(\d+) h=([0-9a-f]+)',ln)
    if m:
        ts=m.group(1); groups.setdefault(ts,[]).append(('g',int(m.group(3)),int(m.group(4)) if False else int(m.group(2)),m.group(5),int(m.group(4)),m.group(6)))
seq={}   # pos -> {key:hash}  (first occurrence per pos)
wins=[]  # list of dicts rows-> {key:hash}
for ts,items in groups.items():
    rows={it[2] for it in items}
    if rows!={0}:
        d={}
        for it in items:
            if it[0]=='L': d[('L',it[1])]=it[3]
            else: d[('g',it[1],it[2])]=it[5]
        pos=[it[2] for it in items]
        wins.append(d)
    else:
        d={}
        for it in items:
            if it[0]=='L': d[('L',it[1])]=it[3]
            else: d[('g',it[1],it[2])]=it[5]
        p=None
        for it in items:
            p=it[2] if it[0]=='g' else None
        # pos from L lines: they carry pos in regex group 2 but not stored in tuple; redo:
wins=[]; seq={}
groups={}
for ln in open(log,errors='ignore'):
    m=re.search(r'(\d\d:\d\d:\d\d\.\d\d\d).*vw hash pos=(\d+) L=(\d+) row=(\d+) a=([0-9a-f]+) m=([0-9a-f]+)',ln)
    if m: groups.setdefault(m.group(1),[]).append((int(m.group(2)),int(m.group(3)),int(m.group(4)),'m',m.group(6))); continue
    m=re.search(r'(\d\d:\d\d:\d\d\.\d\d\d).*vw ghash pos=(\d+) g=(\d+) reg=(\d+) row=(\d+) h=([0-9a-f]+)',ln)
    if m: groups.setdefault(m.group(1),[]).append((int(m.group(2)),int(m.group(3)),int(m.group(5)),'g'+m.group(4),m.group(6)))
for ts,items in groups.items():
    rows={it[2] for it in items}
    d={(it[1],it[3]):it[4] for it in items}
    pos=items[0][0]
    if rows=={0}:
        if pos not in seq: seq[pos]=d
    else:
        wins.append((pos,d,max(r for r in rows)+1))
print(log,"seq pos:",len(seq),"windows:",[w[2] for w in wins])
for (pos,d,W) in wins:
    print(f"window at pos={pos} W={W}")
    for r in range(W):
        s=seq.get(pos+r,{})
        fd=None
        for L in range(48):
            if d.get((L,'m'))!=s.get((L,'m')) and fd is None: fd=L
        gs=[]
        for g in range(2):
            for reg in range(5):
                k=('g%d'%reg, )
                kk=(g,'g%d'%reg)
                gs.append(f"g{g}r{reg}:{'=' if d.get(kk)==s.get(kk) else 'X'}")
        for LL in (0,1,2):
            for reg2 in (5,6):
                k2=(LL,'g%d'%reg2)
                gs.append(f"L{LL}r{reg2}:{'=' if d.get(k2)==s.get(k2) else 'X'}")
        print(f"  row{r} (pos {pos+r}): post-moe first-diff L={fd} | gdn: "+" ".join(gs))
