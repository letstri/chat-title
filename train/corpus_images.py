"""Collects the user's messages that came with screenshots from Claude Code's sessions, with the
text OCR (examples/ocr.m, built) reads off them: corpus_images.py OCR_BINARY OUT.json. Stays local."""
import base64, concurrent.futures, glob, json, os, subprocess, sys, tempfile

seen, found = set(), []
for f in glob.glob(os.path.expanduser('~/.claude/projects/*/*.jsonl')):
    for line in open(f, errors='ignore'):
        if '"image"' not in line: continue
        try: d = json.loads(line)
        except ValueError: continue
        c = (d.get('message') or {}).get('content')
        if d.get('type') != 'user' or d.get('isMeta') or not isinstance(c, list): continue
        text = ' '.join(x.get('text', '') for x in c if isinstance(x, dict) and x.get('type') == 'text').strip()
        shots = [x['source']['data'] for x in c if isinstance(x, dict) and x.get('type') == 'image' and x.get('source', {}).get('type') == 'base64']
        key = (text[:300], shots[0][:2000] if shots else '')
        if not shots or key in seen or text.startswith('<') or len(text) > 6000: continue
        seen.add(key); found.append((text, shots[:4]))


def read(data):
    with tempfile.NamedTemporaryFile(suffix='.png') as t:
        t.write(base64.b64decode(data)); t.flush()
        try: return subprocess.run([sys.argv[1], t.name], capture_output=True, text=True, timeout=60).stdout.strip()
        except subprocess.TimeoutExpired: return ''


with concurrent.futures.ThreadPoolExecutor(4) as pool:
    rows = [{'text': text, 'images': images} for text, images in pool.map(lambda r: (r[0], list(map(read, r[1]))), found) if any(images)]
print(len(rows))
json.dump(rows, open(sys.argv[2], 'w'), ensure_ascii=False)
