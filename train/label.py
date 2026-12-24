"""The teacher: Claude names each message with words copied from it.
label.py MESSAGES.json START END OUT.jsonl appends {"text", "title"} rows. MESSAGES.json holds
strings or {"text"} rows, which may carry "lang" and "images" (the text read off each image);
those are kept in the output."""
import concurrent.futures, json, subprocess, sys, tempfile
PROMPT = '''You title chats in a chat app. For each numbered message below (the first message of a chat), write a short title that says what the chat is about.

Rules:
- Copy ONE UNBROKEN run of consecutive words EXACTLY as they appear in the message (same spelling and word form). Never skip a word in the middle, and do not add, translate, or change any word.
- The run must read as a phrase on its own: it does not start mid-phrase ("many rows are in" from "how many rows are in" is wrong), does not end on a dangling word ("to", "by", "with", "the", "по"), and does not cross from one sentence into the next, or from prose into code.
- 1 to 8 words, usually 3-6. For languages written without spaces (Chinese, Japanese), copy characters the same way: 2 to 12 characters.
- Prefer the action and its object (e.g. "fix login redirect bug", "додати темну тему", "修复登录错误").
- Skip filler: greetings, "please", "can you", "I want", "треба", "мені потрібно", "будь ласка", "请", "ください", file paths unless they are the subject.
- Pasted SQL, code, logs and stack traces: when the message also says something in prose, title it from the prose, unless the prose says nothing ("fix this", "why?"). When there is only an error, take what went wrong, without the "ERROR:" prefix, codes or timestamps. When there is only SQL, take the part that says what it is about (e.g. "FROM orders" or "UPDATE users SET plan"), not a list of columns.
- Role lines, headings and rules ("You are a senior engineer", "# Context") are not the subject: find the task itself.
- Never include a password, token, key or connection string, or a URL when the message says what it is about in words.
- Keep the message's language.
- Some messages come with screenshots, given as the text read off each image. When the message itself says little (only "[Image #1]", "fix this", "що це?"), take the title from the text of ONE image instead: copy its words exactly and in order, choosing what the chat is about (the error, the page or dialog title, what is wrong), not menus, tabs or buttons. When the message says what it wants, title it from the message.

Reply with only a JSON array of strings, one title per message, in order, nothing else.

'''


def shown(r):
    """A message as the teacher sees it: its text, then the text of each image."""
    out = r['text'][:1500]
    for k, image in enumerate(r.get('images', [])):
        out += f'\n[text in image {k + 1}]\n' + image[:1200]
    return out


def ask(msgs):
    body = PROMPT + '\n'.join(f'### {i + 1}\n' + shown(r) for i, r in enumerate(msgs))
    r = subprocess.run(['claude', '-p', '--model', 'sonnet', '--tools', '', '--setting-sources', ''], input=body, capture_output=True, text=True, cwd=tempfile.gettempdir(), timeout=300)
    t = r.stdout.strip(); t = t[t.find('['):t.rfind(']') + 1]
    return json.loads(t)


src, start, end, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
rows = [r if isinstance(r, dict) else {'text': r} for r in json.load(open(src))[start:end]]
batches = [rows[i:i + 25] for i in range(0, len(rows), 25)]
with open(out, 'a') as f, concurrent.futures.ThreadPoolExecutor(8) as pool:
    jobs = {pool.submit(ask, b): b for b in batches}
    for job in concurrent.futures.as_completed(jobs):
        b = jobs[job]
        try: ts = job.result()
        except Exception as e: print('err', e, file=sys.stderr); continue
        if len(ts) != len(b): print('len mismatch', file=sys.stderr); continue
        for r, t in zip(b, ts): f.write(json.dumps({**r, 'title': t}, ensure_ascii=False) + '\n')
        f.flush()
