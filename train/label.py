"""The teacher: Claude names each message with words copied from it.
label.py MESSAGES.json START END OUT.jsonl appends {"text", "title"} rows."""
import json,sys,subprocess,os,re
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python", "chat_title"))
from features import tokens
PROMPT='''You title chats in a chat app. For each numbered message below (the first message of a chat), write a short title that says what the chat is about.

Rules:
- Copy words EXACTLY as they appear in the message (same spelling and word form), keeping their original order. Do not add, translate, or change any word.
- 1 to 6 words, usually 2-5. Prefer the action and its object (e.g. "fix login redirect bug", "додати темну тему").
- Skip filler: greetings, "please", "can you", "I want", "треба", "мені потрібно", "будь ласка", file paths unless they are the subject.
- Keep the message's language.

Reply with only a JSON array of strings, one title per message, in order, nothing else.

'''
def ask(msgs):
    body=PROMPT+'\n'.join(f'### {i+1}\n'+' '.join(t[0] for t in tokens(m)) for i,m in enumerate(msgs))
    r=subprocess.run(['claude','-p','--model','haiku','--tools','','--setting-sources',''],input=body,capture_output=True,text=True,timeout=300)
    t=r.stdout.strip(); t=t[t.find('['):t.rfind(']')+1]
    return json.loads(t)
src,start,end,out=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
msgs=json.load(open(src))[start:end]
with open(out,'a') as f:
    for i in range(0,len(msgs),25):
        b=msgs[i:i+25]
        try: ts=ask(b)
        except Exception as e: print('err',e,file=sys.stderr); continue
        if len(ts)!=len(b): print('len mismatch',file=sys.stderr); continue
        for m,t in zip(b,ts): f.write(json.dumps({'text':m,'title':t},ensure_ascii=False)+'\n')
        f.flush()
