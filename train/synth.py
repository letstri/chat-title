"""Synthetic first messages by topic and style: synth.py FROM TO OUT.jsonl (one seed a call)."""
import json,sys,subprocess,random, tempfile
TOPICS=['frontend React/Vue UI bugs','backend API and databases','DevOps, Docker, CI, deploy','mobile apps','git, PRs, merge conflicts, code review','refactoring and tests','design tweaks, CSS, layout','AI agents, prompts, LLM integration','CLI tools and scripts','performance and memory','auth, billing, payments','data parsing and migrations','native desktop apps, macOS, GPU rendering','docs, READMEs, translations','asking questions about how code works','research: compare libraries, read a URL','small one-line commands','screenshots of bugs ([Image #1])','product ideas and planning features','security and secrets','Rust/Go/Python/TypeScript specifics','editor, terminal, shell config']
STYLE=['mostly Ukrainian, casual, lowercase, sometimes with English tech terms and small typos','mostly English, casual and terse','mostly English, detailed with several sentences and file paths','Ukrainian, detailed, multiple sentences, several requirements','mixed Ukrainian and English in one message','very short: 1-6 words, either language','starts with a screenshot marker like [Image #1] then the request, Ukrainian or English','a subagent brief: starts "You are a subagent spawned by another session." then a concrete task']
def gen(seed):
    random.seed(seed); t=random.sample(TOPICS,2); s=random.choice(STYLE)
    p=f'''Write 30 different realistic FIRST messages that a software developer sends to an AI coding agent to start a new chat. Topics: {t[0]}; {t[1]}. Style: {s}. Vary length (from 3 to 120 words), vary projects, names and intents (fix, add, explain, review, rename, investigate, remove, migrate). Do not number them. Reply with only a JSON array of strings.'''
    r=subprocess.run(['claude','-p','--model','haiku','--tools','','--setting-sources',''],input=p,capture_output=True,text=True,cwd=tempfile.gettempdir(), timeout=300)
    x=r.stdout; return json.loads(x[x.find('['):x.rfind(']')+1])
a,b,out=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
with open(out,'a') as f:
    for seed in range(a,b):
        try:
            for m in gen(seed): f.write(json.dumps(m,ensure_ascii=False)+'\n')
            f.flush()
        except Exception as e: print('err',e,file=sys.stderr)
