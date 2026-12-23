"""Collects the user's messages from Claude Code's sessions: corpus.py OUT.json
(first messages of chats first, then later ones). Stays local: it is the user's own text."""
import json,glob,os,re,random,sys
seen=set(); firsts=[]; others=[]
for f in glob.glob(os.path.expanduser('~/.claude/projects/*/*.jsonl'))+glob.glob(os.path.expanduser('~/.claude/projects/*/*/*.jsonl')):
    first=True
    try:
        for line in open(f,errors='ignore'):
            try: d=json.loads(line)
            except: continue
            if d.get('type')!='user' or d.get('isMeta'): continue
            c=d.get('message',{}).get('content')
            if isinstance(c,list):
                c=' '.join(x.get('text','') for x in c if isinstance(x,dict) and x.get('type')=='text')
            if not isinstance(c,str): continue
            c=c.strip()
            if not c or c.startswith('<') or c.startswith('Caveat') or c.startswith('[Request interrupted'): continue
            if len(c)<4 or len(c)>6000: first=False; continue
            k=c[:300]
            if k in seen: first=False; continue
            seen.add(k)
            (firsts if first and not d.get('isSidechain') else others).append(c)
            first=False
    except Exception: pass
print(len(firsts),len(others))
random.seed(0); random.shuffle(others)
json.dump(firsts+others,open(sys.argv[1],'w'),ensure_ascii=False)
