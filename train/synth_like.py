"""Synthetic first messages in the voice of real ones (never the held-out test messages):
synth_like.py REAL.json TEST.json FROM TO OUT.jsonl."""
import json,sys,subprocess,random, tempfile
test=set(json.load(open(sys.argv[2])))
real=[m for m in json.load(open(sys.argv[1])) if m not in test and not m.startswith('[meter]')]
def gen(seed):
    random.seed(1000+seed); ex=random.sample(real,12)
    exs='\n'.join('- '+json.dumps(e[:600],ensure_ascii=False) for e in ex)
    p=f'''Here are real first messages that one developer sent to an AI coding agent:
{exs}

Write 30 NEW first messages in the same voice, languages, length mix, tone and formatting (including things like [Image #1] markers, code spans, paths, typos, subagent briefs), but about different concrete tasks in different projects. Do not copy the examples. Reply with only a JSON array of strings.'''
    r=subprocess.run(['claude','-p','--model','haiku','--tools','','--setting-sources',''],input=p,capture_output=True,text=True,cwd=tempfile.gettempdir(), timeout=300)
    x=r.stdout; return json.loads(x[x.find('['):x.rfind(']')+1])
a,b,out=int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]
with open(out,'a') as f:
    for seed in range(a,b):
        try:
            for m in gen(seed):
                if isinstance(m,str): f.write(json.dumps(m,ensure_ascii=False)+'\n')
            f.flush()
        except Exception as e: print('err',e,file=sys.stderr)
