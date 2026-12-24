"""Trains the title model and exports it for every runtime.

  python title.py DATA_DIR               train, then export
  python title.py --export CHECKPOINT    export a trained checkpoint again

  python title.py --test MODEL DATA_DIR  score a title.bin on the same held-out rows

DATA_DIR holds teacher rows ({"text", "title"}, from label.py): real*.jsonl from corpus.py;
agents*.jsonl from synth_agents.py; synthl*.jsonl from synth.py and synth_like.py; lang*.jsonl
from synth_lang.py; image_real*.jsonl from corpus_images.py and image_synth*.jsonl from
synth_images.py. About a sixth of the real, agents and image rows is held out: by a hash of
the text, or of the seed for the synthetic ones, so near copies stay on one side; "held" in a row
decides for it, to test on messages newer than any the shipped model learned from.
Training starts from the shipped model/title.bin, so what older data taught it is not lost.
The export writes model/title.bin (SPEC.md), model/fixtures.json (what the int8 model titles a
few messages, which every runtime's tests check), and the copies the runtimes ship.
"""
import base64, glob, json, os, random, struct, sys, zlib
import torch, torch.nn as nn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python", "chat_title"))
from features import tokens, words, features, render, best_run, runs, build_tables, pack_tables, ROWS, FEATURES, MAX_TOKENS, MAX_IMAGE_TOKENS, MAX_COST

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
T = build_tables()
D, LAYERS = 32, 2
# How often training hides each feature of a word: its three hashes most, then the rest.
DROP = torch.tensor([0.5, 0.2, 0.2] + [0.05] * (FEATURES - 3))
torch.manual_seed(0); random.seed(0)


def fold(s):
    return ''.join(chr(T.lower.get(ord(c), ord(c))) for c in s)


def align(ws, title):
    """Which of the words `ws` the teacher's title copied: the first run of them that spells it
    (the message comes first, then each image), or None if no run a title may be does."""
    want = [fold(w[0]) for w in tokens(title, T)]
    n, have = len(want), [fold(w[0]) for w in ws]
    for a in range(len(ws) - n + 1 if n else 0):
        if have[a:a + n] == want and any(r[:2] == (a, a + n) for r in runs([0] * (a + n), ws, T)):
            return [1 if a <= i < a + n else 0 for i in range(len(ws))]
    return None


def run_loss(scores, rows):
    """Cross-entropy of the teacher's run among every run a title may be, by the sum of its
    words' scores: what best_run() decides by, so the ends of a title are learned too."""
    sums = torch.cat([torch.zeros(len(rows), 1), scores.cumsum(1)], 1)
    n = max(len(r[7]) for r in rows)
    ends = torch.zeros(len(rows), n, 2, dtype=torch.long); off = torch.ones(len(rows), n, dtype=torch.bool); gold = torch.zeros(len(rows), dtype=torch.long)
    for i, r in enumerate(rows):
        ends[i, :len(r[7])] = torch.tensor(r[7]); off[i, :len(r[7])] = False
        a = r[1].index(1); gold[i] = r[7].index((a, a + sum(r[1])))
    total = sums.gather(1, ends[..., 1]) - sums.gather(1, ends[..., 0])
    return nn.functional.cross_entropy(total.masked_fill(off, -1e9), gold)


class Scan(nn.Module):
    """A gated linear recurrence each way along the tokens, mixed back into the token vectors."""
    def __init__(s):
        super().__init__()
        s.inf, s.inb = nn.Linear(D, D), nn.Linear(D, D)
        s.decf, s.decb = nn.Parameter(torch.zeros(D)), nn.Parameter(torch.zeros(D))
        s.mix = nn.Linear(3 * D, D)

    def run(s, u, dec, rev):
        a = torch.sigmoid(dec); h = torch.zeros(u.shape[0], D); out = []
        rng = range(u.shape[1] - 1, -1, -1) if rev else range(u.shape[1])
        for t in rng:
            h = a * h + (1 - a) * u[:, t]; out.append(h)
        if rev: out.reverse()
        return torch.stack(out, 1)

    def forward(s, x, mask):
        m = mask.unsqueeze(-1)
        f = s.run(torch.tanh(s.inf(x)) * m, s.decf, False)
        b = s.run(torch.tanh(s.inb(x)) * m, s.decb, True)
        return x + torch.tanh(s.mix(torch.cat([x, f, b], -1)))


class Model(nn.Module):
    def __init__(s):
        super().__init__()
        s.emb = nn.Parameter(torch.randn(ROWS, D) * 0.1)
        s.layers = nn.ModuleList([Scan() for _ in range(LAYERS)])
        s.out = nn.Linear(D, 1)

    def forward(s, idx, mask, drop=None):
        rows = s.emb[idx]
        if drop is not None: rows = rows.masked_fill(drop.unsqueeze(-1), 0)
        x = torch.tanh(rows.sum(2))
        for l in s.layers: x = nn.functional.dropout(l(x, mask), 0.1, s.training)
        return s.out(x).squeeze(-1)


def batch(rows):
    n = max(len(r[0]) for r in rows)
    idx = torch.zeros(len(rows), n, FEATURES, dtype=torch.long); y = torch.zeros(len(rows), n); m = torch.zeros(len(rows), n)
    for i, (f, k) in enumerate(rows):
        idx[i, :len(f)] = torch.tensor(f); y[i, :len(k)] = torch.tensor(k, dtype=torch.float); m[i, :len(f)] = 1
    return idx, y, m


def pick(s, words):
    a, b = best_run(s, words, T)
    return [1 if a <= i < b else 0 for i in range(len(s))]


def evaluate(model, rows):
    """Word F1 against the teacher, and the share of titles it matches exactly."""
    model.eval(); tp = fp = fn = exact = 0
    with torch.no_grad():
        for i in range(0, len(rows), 256):
            b = rows[i:i + 256]; idx, y, m = batch([(r[0], r[1]) for r in b])
            p = model(idx, m)
            for j, r in enumerate(b):
                k = pick(p[j, :len(r[1])].tolist(), r[4])
                tp += sum(a and g for a, g in zip(k, r[1])); fp += sum(a and not g for a, g in zip(k, r[1])); fn += sum(g and not a for a, g in zip(k, r[1]))
                exact += k == r[1]
    model.train()
    pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return round(2 * pr * rc / max(pr + rc, 1e-9), 3), round(exact / max(len(rows), 1), 3)


def row(d):
    """(features, kept, text, title, words, row, images, runs), or None when the words cannot make the title."""
    ws = words(d['text'], d.get('images', []), T)
    k = align(ws, d['title'])
    if k is None: return None
    return features(ws, T), k, d['text'], d['title'], ws, d, d.get('images', []), [r[:2] for r in runs([0] * len(ws), ws, T)]


def load(paths):
    """row() of every teacher row in the files, and how many the words cannot make."""
    rows, dropped = [], 0
    for p in paths:
        for line in open(p):
            d = json.loads(line)
            if not isinstance(d.get('title'), str) or not isinstance(d.get('text'), str): continue
            # Final prefixes later messages with its meter line; first messages never have one.
            if d['text'].startswith('[meter]'): d['text'] = d['text'].split('\n', 1)[-1]
            r = row(d)
            if r: rows.append(r)
            else: dropped += 1
    return rows, dropped


# What people type next to a screenshot that says it all, so the title comes from the image.
VAGUE = ['fix this', 'fix', 'why?', 'what is this?', "what's wrong here?", 'help', '?', 'look', 'this is broken', 'any idea?', 'see screenshot', 'same again',
         'що це?', 'що це таке', 'чому так?', 'пофікси', 'виправ це', 'глянь', 'поправ', 'не працює', 'знову', 'що тут не так?', 'що робити?',
         'что это?', 'почини', 'co to jest?', 'napraw to', 'was ist das?', 'warum?', 'corrige ça', "c'est quoi ?", '¿qué es esto?', 'arregla esto', 'o que é isso?',
         "cos'è questo?", 'bu ne?', 'düzelt', 'ما هذا؟', 'מה זה?', 'यह क्या है?', '这是什么？', '修一下', 'これは何？', '直して', '이게 뭐야?', '고쳐줘', 'cái gì đây?', 'ini apa?']


def vague(rows):
    """Rows titled from an image, once more with a message that says nothing."""
    out = []
    for r in rows:
        if any(k and w[5] for k, w in zip(r[1], r[4])):
            pick_ = random.Random(r[2] + r[3])
            out.append(row({**r[5], 'text': pick_.choice(['[Image #1] ', '[Image #1] ', '']) + pick_.choice(VAGUE)}))
    return [r for r in out if r]


def held_out(r):
    if 'held' in r[5]: return r[5]['held']
    return zlib.crc32(str(r[5].get('seed', r[2])).encode()) % 6 == 0


def test_sets(data):
    """The rows of each kind, and the held-out ones to score: name -> rows."""
    kinds = {}
    for name in ['real', 'agents', 'synthl', 'lang', 'image_real', 'image_synth']:
        kinds[name], dropped = load(sorted(glob.glob(f'{data}/{name}*.jsonl')))
        print(f'{name} {len(kinds[name])} (+{dropped} not copied)')
    tests = {'real': [r for r in kinds['real'] if held_out(r)], 'screenshots': [r for r in kinds['image_real'] if held_out(r)]}
    shots = [r for r in kinds['image_synth'] if held_out(r)]
    tests['synthetic screenshots'] = shots
    tests['screenshots, vague message'] = vague(tests['screenshots'] + shots)
    agents = [r for r in kinds['agents'] if held_out(r)]
    for kind, name in [('db', 'databases'), ('agent', 'coding agents')]:
        rows = [r for r in agents if r[5]['kind'] == kind]
        tests[name] = [r for r in rows if r[5]['lang'] in ('English', 'Ukrainian')]
        tests[name + ', other languages'] = [r for r in rows if r[5]['lang'] not in ('English', 'Ukrainian')]
    return kinds, {k: v for k, v in tests.items() if v}


def report(model, tests):
    for name, rows in tests.items(): print(f'  {name:32} f1/exact {evaluate(model, rows)} of {len(rows)}')


def main():
    data = sys.argv[1]
    kinds, tests = test_sets(data)
    # Real rows are few and matter most, so they count three times.
    train = [r for name, times in [('real', 3), ('agents', 1), ('image_real', 3)] for r in kinds[name] * times if not held_out(r)]
    train += kinds['synthl'] + kinds['lang'] + [r for r in kinds['image_synth'] if not held_out(r)] * 2
    train += vague([r for name in ['image_real', 'image_synth'] for r in kinds[name] if not held_out(r)])
    model = Model(); read_model(model, f'{ROOT}/model/title.bin')
    print('before:'); report(model, tests)
    epochs, lr = 8, 3e-3
    average = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.998))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * ((len(train) + 63) // 64))
    lossf = nn.BCEWithLogitsLoss(reduction='none', pos_weight=torch.tensor(3.0))
    for ep in range(epochs):
        random.shuffle(train)
        for i in range(0, len(train), 64):
            rows = train[i:i + 64]
            idx, y, m = batch([(r[0], r[1]) for r in rows])
            # Feature dropout so the model does not lean on the hashes of words it has seen.
            drop = torch.rand(idx.shape) < DROP
            s = model(idx, m, drop)
            loss = run_loss(s, rows) + 0.5 * (lossf(s, y) * m).sum() / m.sum()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); average.update_parameters(model)
        print(f'epoch {ep + 1} loss {loss.item():.3f}', {k: evaluate(average.module, v)[0] for k, v in tests.items()}, flush=True)
    model = average.module
    quantize(model)
    print('int8:'); report(model, tests)
    torch.save(model.state_dict(), f'{data}/title.pt')
    export(model)


NAMES = ['emb'] + [f'layers.{l}.{n}' for l in range(LAYERS) for n in ['inf.weight', 'inf.bias', 'inb.weight', 'inb.bias', 'decf', 'decb', 'mix.weight', 'mix.bias']] + ['out.weight', 'out.bias']


def read_model(model, path):
    """Loads the weights of a title.bin of this shape into `model`."""
    blob = open(path, 'rb').read()
    at = 52 + 8 * sum(struct.unpack_from('<4I', blob, 36))
    heads = [struct.unpack_from('<If', blob, at + 8 * i) for i in range(len(NAMES))]
    at += 8 * len(NAMES); sd = model.state_dict()
    for name, (n, sc) in zip(NAMES, heads):
        sd[name].copy_(torch.frombuffer(bytearray(blob[at:at + n]), dtype=torch.int8).float().view_as(sd[name]) * sc)
        at += n


def scale(t):
    """The f32 step of a tensor's int8 levels, as title.blood multiplies by it."""
    return torch.tensor(max(t.abs().max().item(), 1e-8) / 127, dtype=torch.float32).item()


def quantize(model):
    """Rounds every tensor to the int8 levels it is exported as, so tests see what Blood runs."""
    sd = model.state_dict()
    with torch.no_grad():
        for n in NAMES:
            sc = scale(sd[n]); sd[n].copy_(torch.round(sd[n] / sc).clamp(-127, 127) * sc)


def export(model):
    """Writes model/title.bin, the one file every runtime reads, and model/fixtures.json, then
    the copies each runtime ships: weights.blood and title_tests.blood for Blood,
    js/weights.js for JavaScript, python/chat_title/title.bin for Python and rust/title.bin
    for Rust."""
    sd = model.state_dict()
    q, scales = [], []
    for n in NAMES:
        t = sd[n].float().flatten(); sc = scale(t)
        q.append(torch.round(t / sc).clamp(-127, 127).to(torch.int8).numpy()); scales.append(sc)
    tables = pack_tables(T)
    head = struct.pack('<4s8I', b'CTTL', 3, D, LAYERS, ROWS, MAX_TOKENS, MAX_IMAGE_TOKENS, MAX_COST, len(NAMES)) + tables
    head += b''.join(struct.pack('<If', len(t), sc) for t, sc in zip(q, scales))
    blob = head + b''.join(t.tobytes() for t in q)
    os.makedirs(f'{ROOT}/model', exist_ok=True)
    open(f'{ROOT}/model/title.bin', 'wb').write(blob)
    os.makedirs(f'{ROOT}/python/chat_title', exist_ok=True)
    open(f'{ROOT}/python/chat_title/title.bin', 'wb').write(blob)
    open(f'{ROOT}/rust/title.bin', 'wb').write(blob)
    with open(f'{ROOT}/js/weights.js', 'w') as f:
        f.write('// Generated by train/title.py from model/title.bin. Do not edit.\n')
        f.write(f'export default "{base64.b64encode(blob).decode()}";\n')
    flat = [int(x) for t in q for x in t.tolist()]
    table_words = list(struct.unpack(f'<{len(tables) // 4}I', tables))
    with open(f'{ROOT}/weights.blood', 'w') as f:
        f.write('namespace chat_title\n\n// Generated by train/title.py from model/title.bin. Do not edit.\n\n')
        f.write('/// The Unicode tables as title.bin stores them: four counts, then lower pairs, upper pairs,\n/// punctuation ranges and solo ranges, two words each.\n')
        f.write(f'pub const TITLE_TABLES: [u32; {len(table_words)}] = [')
        for i in range(0, len(table_words), 16): f.write('\n    ' + ', '.join(map(str, table_words[i:i + 16])) + ',')
        f.write('\n]\n\n/// One scale per tensor.\n')
        f.write(f'pub const TITLE_SCALES: [f32; {len(scales)}] = [{", ".join(repr(float(x)) for x in scales)}]\n\n')
        f.write('/// The tensors as int8, in the order title.blood reads them.\n')
        f.write(f'pub const TITLE_WEIGHTS: [i8; {len(flat)}] = [')
        for i in range(0, len(flat), 64): f.write('\n    ' + ', '.join(map(str, flat[i:i + 64])) + ',')
        f.write('\n]\n')
    print('wrote model/title.bin', len(blob), 'bytes,', len(flat), 'weights')
    cases = []
    with torch.no_grad():
        for case in PARITY:
            text, images = case if isinstance(case, tuple) else (case, [])
            ws = words(text, images, T)
            sc = model(*batch([(features(ws, T), [0] * len(ws))])[::2])[0].tolist() if ws else []
            cases.append({'text': text, 'images': images, 'title': render(ws, *best_run(sc, ws, T), T) if ws else '', 'scores': [round(x, 4) for x in sc],
                          'settings': [{**s, 'title': limited(ws, sc, s)} for s in LIMITS if margin(sc, ws, s) >= 0.05]})
            if ws and margin(sc, ws) < 0.05: print('warning: a near tie in', repr(text))
    json.dump(cases, open(f'{ROOT}/model/fixtures.json', 'w'), ensure_ascii=False, indent=1)
    with open(f'{ROOT}/title_tests.blood', 'w') as f:
        f.write('namespace chat_title\n\n// Generated by train/title.py from model/fixtures.json: what the int8 model in PyTorch\n// titles these messages, so the Blood inference is checked against it.\n\ntest "the title model matches its training" {\n')
        for c in cases: f.write(f'    assert with_images({json.dumps(c["text"], ensure_ascii=False)}, {blood_list(c["images"])}) == {json.dumps(c["title"], ensure_ascii=False)}\n')
        f.write('}\n\ntest "the title model scores words as in training" {\n')
        for c in cases:
            if not c['scores']: continue
            f.write(f'    near(scores(words({json.dumps(c["text"], ensure_ascii=False)}, {blood_list(c["images"])})), [{", ".join(repr(float(x)) for x in c["scores"])}])\n')
        # A test for each setting, so none runs longer than the test timeout.
        for s in LIMITS:
            f.write(f'}}\n\ntest "the title model keeps to {" and ".join(f"{k} {n}" for k, n in s.items())}" {{\n')
            options = ', '.join(f'{k}: .Some({n})' for k, n in s.items())
            for c in cases:
                for want in [x['title'] for x in c['settings'] if {k: n for k, n in x.items() if k != 'title'} == s]:
                    f.write(f'    assert with_options({json.dumps(c["text"], ensure_ascii=False)}, {blood_list(c["images"])}, Options {{ {options} }}) == {json.dumps(want, ensure_ascii=False)}\n')
        f.write('}\n\ntest "the title model has no max length unless told" {\n')
        for k, c in enumerate(cases):
            none = ('Options {}', 'Options { max_length: .None }', 'Options { max_length: .Some(18446744073709551615) }')[k % 3]
            f.write(f'    assert with_options({json.dumps(c["text"], ensure_ascii=False)}, {blood_list(c["images"])}, {none}) == {json.dumps(c["title"], ensure_ascii=False)}\n')
        f.write('}\n\npriv fn near(got: Vec<f32>, want: [f32]) {\n    assert got.len() == want.len()\n    for i in 0..got.len() { assert std.f32.abs(got[i] - want[i]) < 0.002 }\n}\n')


# The settings the fixtures also give each message's title under, but for those where the best run
# is a near tie, which float differences could flip.
LIMITS = [{'max_length': n} for n in [0, 1, 3, 6, 12, 24]] + [{'min_length': n} for n in [12, 24, 100]] + [{'max_length': 30, 'min_length': 20}, {'max_length': 12, 'min_length': 24}]


def limited(ws, sc, settings):
    """The title under `settings`, or '' when no word is as short as max_length."""
    run = best_run(sc, ws, T, **settings) if ws else None
    return render(ws, *run, T) if run else ''


def blood_list(xs):
    return '[' + ', '.join(json.dumps(x, ensure_ascii=False) for x in xs) + ']'


def margin(s, words, settings={}):
    """How far the best run's score is above the next best, so float differences cannot flip it,
    among the runs the settings allow."""
    sums = sorted((total for _, _, total in runs(s, words, T, **settings)), reverse=True)
    return sums[0] - sums[1] if len(sums) > 1 else 1.0


PARITY = [
    'fix the build',
    'додай темну тему в налаштування і збережи вибір користувача',
    'Add a Settings page to this app: a nav link, a page with a theme choice and a save button.',
    '[Image #1] кнопка зберегти не працює на мобільному, пофікси',
    'You are a subagent spawned by another session. Review GitHub PR #42 of this repository and report blockers.',
    'чому не відкривається модалка після логіну? глянь LoginForm.tsx',
    'Can you explain how the server replays chats to the window?',
    'перенеси логіку оплати в окремий сервіс billing',
    'Migrate the users table to add an archived_at column, nullable, and update the ORM model.',
    'hi',
    '  ...  ',
    '登录页面在手机上显示不正常，帮我修复一下CSS',
    'ログイン画面でボタンが反応しないので直してください',
    '로그인 페이지에서 버튼이 작동하지 않아요, 고쳐주세요',
    'Bitte füge einen Dark Mode zu den Einstellungen hinzu',
    'Corrige el error de validación en el formulario de registro',
    'أضف وضعًا داكنًا إلى صفحة الإعدادات',
    'लॉगिन पेज पर बटन काम नहीं कर रहा है, इसे ठीक करो',
    'แก้บั๊กหน้าล็อกอิน ปุ่มกดไม่ได้',
    'Πρόσθεσε έλεγχο για κενό email στη φόρμα εγγραφής',
    ('[Image #1]', ['localhost:3000\nUnhandled Runtime Error\nTypeError: Cannot read properties of undefined (reading \'map\')\nsrc/components/OrderList.tsx (24:18)\nCall Stack\nOrderList']),
    ('[Image #1] що це?', ['Settings\nAccount\nBilling\nPayment failed\nYour card was declined. Update your payment method to keep your plan.\nUpdate card\nCancel']),
    ('[Image #1] поправ відступи на цій сторінці', ['Profile\nEdit profile\nName\nEmail\nSave changes']),
    ('', ['$ npm run build\n> vite build\nerror during build:\nRollupError: Could not resolve "./utils/date" from "src/pages/Report.tsx"']),
    'iPhone layout is off after the update',
    'package.json is broken after npm install',
    '\ufefffix the\u200b build\u202e now',
    'µs timings are too slow in the profiler',
    '[Image #1] ',
    'I want to do it in a way that is ok',
    '𐐨𐐩𐐪',
    '日本語text',
    '😀',
    ('[Image #1] [Image #2]', ['ログイン\nメールアドレス\nパスワード\nログインできません。もう一度お試しください。', 'Console\n401 Unauthorized POST /api/session']),
]


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[1] == '--export':
        m = Model(); m.load_state_dict(torch.load(sys.argv[2])); m.eval(); export(m)
    elif len(sys.argv) > 3 and sys.argv[1] == '--test':
        m = Model(); read_model(m, sys.argv[2]); report(m, test_sets(sys.argv[3])[1])
    else:
        main()
