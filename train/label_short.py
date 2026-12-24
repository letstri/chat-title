"""The teacher for titles under a max length: label_short.py ROWS.jsonl... OUT.jsonl. Takes rows of
label.py, gives each a limit, and asks Claude for a title that short. A title that already fits is
kept. Rows get "limit", and "title" is the short one."""
import concurrent.futures, json, os, subprocess, sys, tempfile, zlib
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'python'))
from chat_title.sql import split

LIMITS = [18, 22, 26, 30, 30, 30, 30, 36, 40]
PROMPT = '''You title chats in a chat app whose sidebar is narrow. For each numbered message below (the first message of a chat) write a title of AT MOST the number of characters given with it, spaces included.

Rules:
- Use only words copied EXACTLY from the message (same spelling and word form), in the order they appear there. All words come from one sentence, close together.
- You may leave out words in between, at most 4, but the result must still read as a natural short phrase in the message's language: "how many customers have never placed an order" -> "customers never placed an order", "add a dark mode toggle to the dashboard" -> "add dark mode toggle", "покажи топ 10 клієнтів за сумою замовлень" -> "топ 10 клієнтів за сумою".
- A complete short phrase beats a longer cut-off one: never end on a dangling word ("to", "by", "have", "the", "за", "на"), never stop where a noun is missing.
- Keep what tells this chat from others: the action and its object, the error, the table or feature.
- Never include a password, token, key or connection string.
- When a message says little and comes with screenshot text, take the words from the text of one image.
- The full title given with each message shows what it is about; you may pick other words.

Reply with only a JSON array of strings, one title per message, in order, nothing else.

'''


def ask(rows):
    body = PROMPT
    for i, r in enumerate(rows):
        body += f'### {i + 1} (at most {r["limit"]} characters; full title: {r["title"]})\n' + split(r['text'])[0][:1200]
        for k, image in enumerate(r.get('images', [])): body += f'\n[text in image {k + 1}]\n' + image[:1000]
        body += '\n'
    x = subprocess.run(['claude', '-p', '--model', 'sonnet', '--tools', '', '--setting-sources', ''], input=body, capture_output=True, text=True, cwd=tempfile.gettempdir(), timeout=300).stdout
    titles = json.loads(x[x.find('['):x.rfind(']') + 1])
    if len(titles) != len(rows): raise ValueError('len mismatch')
    return [{**r, 'title': t} for r, t in zip(rows, titles)]


rows = [json.loads(l) for p in sys.argv[1:-1] for l in open(p)]
rows = [{**r, 'limit': LIMITS[zlib.crc32(r['text'].encode()) % len(LIMITS)]} for r in rows if isinstance(r['title'], str) and r['title']]
long = [r for r in rows if len(r['title']) > r['limit']]
with open(sys.argv[-1], 'a') as f, concurrent.futures.ThreadPoolExecutor(8) as pool:
    for r in rows:
        if len(r['title']) <= r['limit']: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    for job in concurrent.futures.as_completed([pool.submit(ask, long[i:i + 25]) for i in range(0, len(long), 25)]):
        try: out = job.result()
        except Exception as e: print('err', e, file=sys.stderr); continue
        for r in out:
            # Claude counts characters badly; a title a bit too long is a good one for that length.
            if isinstance(r['title'], str): r['limit'] = max(r['limit'], len(r['title']))
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
        f.flush()
