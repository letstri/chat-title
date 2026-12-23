"""The teacher: Claude names each message with words copied from it.
label.py MESSAGES.json START END OUT.jsonl appends {"text", "title"} rows (and "lang" when the
messages are {"lang", "text"} rows from synth_lang.py)."""
import json, subprocess, sys
PROMPT = '''You title chats in a chat app. For each numbered message below (the first message of a chat), write a short title that says what the chat is about.

Rules:
- Copy words EXACTLY as they appear in the message (same spelling and word form), keeping their original order. Do not add, translate, or change any word.
- 1 to 6 words, usually 2-5. For languages written without spaces (Chinese, Japanese), copy characters the same way: 2 to 12 characters.
- Prefer the action and its object (e.g. "fix login redirect bug", "додати темну тему", "修复登录错误").
- Skip filler: greetings, "please", "can you", "I want", "треба", "мені потрібно", "будь ласка", "请", "ください", file paths unless they are the subject.
- Keep the message's language.

Reply with only a JSON array of strings, one title per message, in order, nothing else.

'''


def ask(msgs):
    body = PROMPT + '\n'.join(f'### {i + 1}\n' + m[:1500] for i, m in enumerate(msgs))
    r = subprocess.run(['claude', '-p', '--model', 'haiku', '--tools', '', '--setting-sources', ''], input=body, capture_output=True, text=True, timeout=300)
    t = r.stdout.strip(); t = t[t.find('['):t.rfind(']') + 1]
    return json.loads(t)


src, start, end, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
rows = [r if isinstance(r, dict) else {'text': r} for r in json.load(open(src))[start:end]]
with open(out, 'a') as f:
    for i in range(0, len(rows), 25):
        b = rows[i:i + 25]
        try: ts = ask([r['text'] for r in b])
        except Exception as e: print('err', e, file=sys.stderr); continue
        if len(ts) != len(b): print('len mismatch', file=sys.stderr); continue
        for r, t in zip(b, ts): f.write(json.dumps({**r, 'title': t}, ensure_ascii=False) + '\n')
        f.flush()
