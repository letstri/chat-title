"""Synthetic first messages that come with screenshots: synth_images.py REAL_IMAGES.json FROM TO OUT.jsonl.
Rows are {"lang", "text", "images"}, where each image is the text OCR would read off it.
REAL_IMAGES.json holds real {"text", "images"} rows (with OCR text) to copy the voice of."""
import json, random, subprocess, sys, tempfile

LANGS = ['English', 'Ukrainian', 'Russian', 'Polish', 'German', 'French', 'Spanish', 'Portuguese (Brazil)', 'Italian',
         'Turkish', 'Arabic', 'Hebrew', 'Persian', 'Hindi', 'Chinese (Simplified)', 'Japanese', 'Korean', 'Vietnamese',
         'Thai', 'Indonesian', 'Czech', 'Dutch', 'Greek', 'Georgian']
KINDS = ['a browser error page or console error', 'a terminal with a failing command and its output', 'a mobile app screen with a layout bug',
         'a settings or form page of a web app', 'a CI or GitHub Actions log', 'an IDE with a compiler or type error', 'a dashboard with wrong numbers',
         'a design mockup or Figma frame', 'a crash dialog or stack trace', 'a pull request or code review page', 'a chat or email UI',
         'a database or admin table view', 'a billing or pricing page', 'a login or signup screen', 'a desktop app window with a glitch']

real = json.load(open(sys.argv[1]))


def gen(seed):
    random.seed(9000 + seed)
    lang = LANGS[seed % len(LANGS)]
    exs = '\n'.join(json.dumps({'text': r['text'][:300], 'images': [t[:400] for t in r['images']]}, ensure_ascii=False) for r in random.sample(real, 4))
    kinds = ', '.join(random.sample(KINDS, 4))
    p = f'''A developer starts a chat with an AI coding agent by pasting one or two screenshots and a message. Here are real examples, where each image is given as the text that OCR reads off the screenshot (line by line, with OCR noise, UI labels, buttons and menus):
{exs}

Write 25 NEW examples. The developer writes in {lang}; the screenshots show {kinds} (UI text in {lang} or English, code and errors usually in English). Vary the message: often only "[Image #1]" or a few words ("fix this", "що це?", "why"), sometimes a full request that names what is in the screenshot. The OCR text should be realistic: 3 to 40 lines, including irrelevant chrome (tabs, menus, timestamps, buttons). Reply with only a JSON array of objects {{"text": "...", "images": ["...", ...]}}.'''
    r = subprocess.run(['claude', '-p', '--model', 'haiku', '--tools', '', '--setting-sources', ''], input=p, capture_output=True, text=True, cwd=tempfile.gettempdir(), timeout=400)
    x = r.stdout
    return lang, json.loads(x[x.find('['):x.rfind(']') + 1])


a, b, out = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
with open(out, 'a') as f:
    for seed in range(a, b):
        try:
            lang, rows = gen(seed)
            for r in rows:
                if isinstance(r, dict) and isinstance(r.get('text'), str) and isinstance(r.get('images'), list) and r['images'] and all(isinstance(t, str) for t in r['images']):
                    f.write(json.dumps({'lang': lang, 'text': r['text'], 'images': r['images']}, ensure_ascii=False) + '\n')
            f.flush()
        except Exception as e: print('err', e, file=sys.stderr)
