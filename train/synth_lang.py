"""Synthetic first messages in other languages, in the voice of real ones (never the held-out
test messages): synth_lang.py REAL.json TEST.json FROM TO OUT.jsonl. Rows are {"lang", "text"}."""
import json, random, subprocess, sys, tempfile

LANGS = ['English', 'Ukrainian', 'Russian', 'Polish', 'Czech', 'German', 'Dutch', 'French', 'Spanish',
         'Portuguese (Brazil)', 'Italian', 'Romanian', 'Hungarian', 'Swedish', 'Finnish', 'Greek', 'Turkish',
         'Arabic', 'Hebrew', 'Persian', 'Hindi', 'Bengali', 'Urdu', 'Tamil', 'Chinese (Simplified)',
         'Chinese (Traditional)', 'Japanese', 'Korean', 'Vietnamese', 'Thai', 'Indonesian', 'Malay',
         'Filipino', 'Swahili', 'Georgian', 'Armenian', 'Kazakh', 'Serbian', 'Bulgarian', 'Lithuanian']

test = set(json.load(open(sys.argv[2])))
real = [m for m in json.load(open(sys.argv[1])) if m not in test and not m.startswith('[meter]')]


def gen(seed):
    random.seed(5000 + seed)
    lang = LANGS[seed % len(LANGS)]
    exs = '\n'.join('- ' + json.dumps(e[:500], ensure_ascii=False) for e in random.sample(real, 10))
    p = f'''Here are real first messages that a developer sent to an AI coding agent (in Ukrainian and English):
{exs}

Write 30 NEW first messages that a developer whose native language is {lang} would send to an AI coding agent, written in {lang} the way such developers really write (casual, technical terms, code spans, paths and library names often left in English). Match the length mix, tone and formatting of the examples ([Image #1] markers, typos, subagent briefs, one-word requests, long multi-sentence tasks), but about different concrete tasks. Reply with only a JSON array of strings.'''
    r = subprocess.run(['claude', '-p', '--model', 'haiku', '--tools', '', '--setting-sources', ''], input=p, capture_output=True, text=True, cwd=tempfile.gettempdir(), timeout=300)
    x = r.stdout
    return lang, json.loads(x[x.find('['):x.rfind(']') + 1])


a, b, out = int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
with open(out, 'a') as f:
    for seed in range(a, b):
        try:
            lang, ms = gen(seed)
            for m in ms:
                if isinstance(m, str): f.write(json.dumps({'lang': lang, 'text': m}, ensure_ascii=False) + '\n')
            f.flush()
        except Exception as e: print('err', e, file=sys.stderr)
