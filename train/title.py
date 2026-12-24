"""Trains the title model and exports it for every runtime.

  python title.py DATA_DIR               train, then export
  python title.py --export CHECKPOINT    export a trained checkpoint again

DATA_DIR holds teacher rows ({"text", "title"}, from label.py): real*.jsonl from corpus.py, of
which a sixth is held out as the test set; synthl*.jsonl from synth.py and synth_like.py; and
lang*.jsonl from synth_lang.py (with "lang"), of which a sixth of each language is held out;
image_real*.jsonl (real messages with the OCR text of their screenshots, in "images"), of which
a quarter is held out, and image_synth*.jsonl from synth_images.py.
The export writes model/title.bin (SPEC.md), model/fixtures.json (what the int8 model titles a
few messages, which every runtime's tests check), and the copies the runtimes ship.
"""
import base64, collections, glob, json, os, random, struct, sys
import torch, torch.nn as nn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python", "chat_title"))
from features import tokens, words, features, render, best_run, runs, build_tables, pack_tables, ROWS, FEATURES, MAX_TOKENS, MAX_IMAGE_TOKENS, MAX_COST

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
T = build_tables()
D, LAYERS = 32, 2
torch.manual_seed(0); random.seed(0)


def fold(s):
    return ''.join(chr(T.lower.get(ord(c), ord(c))) for c in s)


def align(ws, title):
    """Which of the words `ws` the teacher's title copied, in order and from one source (the
    message first, then each image), or None if it did not copy them."""
    want = [fold(w[0]) for w in tokens(title, T)]
    for source in sorted({w[5] for w in ws}):
        keep, at, ok = [0] * len(ws), 0, bool(want)
        for w in want:
            while at < len(ws) and (ws[at][5] != source or fold(ws[at][0]) != w): at += 1
            if at == len(ws): ok = False; break
            keep[at] = 1; at += 1
        if ok: return keep
    return None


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

    def forward(s, idx, mask):
        x = torch.tanh(s.emb[idx].sum(2))
        for l in s.layers: x = l(x, mask)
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


def load(paths):
    """(features, kept, text, title, words, lang, images) for every row whose title the words can make."""
    rows, dropped = [], 0
    for p in paths:
        for line in open(p):
            d = json.loads(line)
            if not isinstance(d.get('title'), str) or not isinstance(d.get('text'), str): continue
            # Final prefixes later messages with its meter line; first messages never have one.
            if d['text'].startswith('[meter]'): d['text'] = d['text'].split('\n', 1)[-1]
            ws = words(d['text'], d.get('images', []), T)
            k = align(ws, d['title'])
            if k is None: dropped += 1; continue
            rows.append((features(ws, T), k, d['text'], d['title'], ws, d.get('lang', ''), d.get('images', [])))
    return rows, dropped


def main():
    data = sys.argv[1]
    real, dr = load(sorted(glob.glob(f'{data}/real*.jsonl')))
    synth, ds = load(sorted(glob.glob(f'{data}/synthl*.jsonl')))
    langs, dl = load(sorted(glob.glob(f'{data}/lang*.jsonl')))
    shots, dsh = load(sorted(glob.glob(f'{data}/image_real*.jsonl')))
    fake_shots, dfs = load(sorted(glob.glob(f'{data}/image_synth*.jsonl')))
    print(f'real {len(real)} (+{dr} not copied), synthetic {len(synth)} (+{ds}), other languages {len(langs)} (+{dl}), '
          f'with images: real {len(shots)} (+{dsh}), synthetic {len(fake_shots)} (+{dfs})')
    random.shuffle(real); random.shuffle(langs); random.shuffle(shots)
    shot_test = shots[:len(shots) // 4]
    by_lang = collections.defaultdict(list)
    for r in langs: by_lang[r[5]].append(r)
    test = real[:len(real) // 6]
    lang_test = {l: rs[:len(rs) // 6] for l, rs in by_lang.items()}
    train = real[len(real) // 6:] + synth + [r for l, rs in by_lang.items() for r in rs[len(rs) // 6:]] + shots[len(shots) // 4:] * 3 + fake_shots
    model = Model(); opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    epochs = 8
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=epochs * ((len(train) + 63) // 64))
    lossf = nn.BCEWithLogitsLoss(reduction='none', pos_weight=torch.tensor(3.0))
    all_lang_test = [r for rs in lang_test.values() for r in rs]
    for ep in range(epochs):
        random.shuffle(train)
        for i in range(0, len(train), 64):
            idx, y, m = batch([(r[0], r[1]) for r in train[i:i + 64]])
            # Feature dropout so the model does not lean on the word hash alone.
            drop = (torch.rand(idx.shape[:2]) < 0.2).unsqueeze(-1) & (torch.arange(FEATURES) == 0)
            idx = torch.where(drop, torch.zeros_like(idx), idx)
            loss = (lossf(model(idx, m), y) * m).sum() / m.sum()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if ep % 5 == 4 or ep == epochs - 1:
            print(f'epoch {ep + 1} loss {loss.item():.3f} real test {evaluate(model, test)} languages test {evaluate(model, all_lang_test)} images test {evaluate(model, shot_test)}')
    quantize(model)
    print(f'int8: real test f1/exact {evaluate(model, test)}, languages {evaluate(model, all_lang_test)}, with images {evaluate(model, shot_test)}')
    print(f'  with images, title from an image: {sum(any(k and w[5] for k, w in zip(r[1], r[4])) for r in shot_test)} of {len(shot_test)} (teacher)')
    for l in sorted(lang_test): print(f'  {l:24} {evaluate(model, lang_test[l])} of {len(lang_test[l])}')
    model.eval()
    with torch.no_grad():
        for r in test[:10] + [rs[0] for rs in lang_test.values() if rs][:30] + shot_test[:20]:
            k = pick(model(*batch([(r[0], r[1])])[::2])[0].tolist(), r[4])
            a = k.index(1); b = a + sum(k)
            print(f'{render(r[4], a, b, T)!r:45} teacher {r[3]!r:40} <- {r[2][:60]!r}')
    torch.save(model.state_dict(), f'{data}/title.pt')
    export(model)


NAMES = ['emb'] + [f'layers.{l}.{n}' for l in range(LAYERS) for n in ['inf.weight', 'inf.bias', 'inb.weight', 'inb.bias', 'decf', 'decb', 'mix.weight', 'mix.bias']] + ['out.weight', 'out.bias']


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
                          'settings': [{'max_length': n, 'title': limited(ws, sc, n)} for n in LIMITS if margin(sc, ws, n) >= 0.05]})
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
        for n in LIMITS:
            f.write(f'}}\n\ntest "the title model keeps to a max length of {n}" {{\n')
            for c in cases:
                for want in [s['title'] for s in c['settings'] if s['max_length'] == n]:
                    f.write(f'    assert with_options({json.dumps(c["text"], ensure_ascii=False)}, {blood_list(c["images"])}, Options {{ max_length: .Some({n}) }}) == {json.dumps(want, ensure_ascii=False)}\n')
        f.write('}\n\ntest "the title model has no max length unless told" {\n')
        for k, c in enumerate(cases):
            none = ('Options {}', 'Options { max_length: .None }', 'Options { max_length: .Some(18446744073709551615) }')[k % 3]
            f.write(f'    assert with_options({json.dumps(c["text"], ensure_ascii=False)}, {blood_list(c["images"])}, {none}) == {json.dumps(c["title"], ensure_ascii=False)}\n')
        f.write('}\n\npriv fn near(got: Vec<f32>, want: [f32]) {\n    assert got.len() == want.len()\n    for i in 0..got.len() { assert std.f32.abs(got[i] - want[i]) < 0.002 }\n}\n')


# The max lengths (the max_length setting) the fixtures also give each message's title for, but
# for those where the best run is a near tie, which float differences could flip.
LIMITS = [0, 1, 3, 6, 12, 24]


def limited(ws, sc, n):
    """The title of at most `n` characters, or '' when no word is that short."""
    run = best_run(sc, ws, T, n) if ws else None
    return render(ws, *run, T) if run else ''


def blood_list(xs):
    return '[' + ', '.join(json.dumps(x, ensure_ascii=False) for x in xs) + ']'


def margin(s, words, max_length=None):
    """How far the best run's score is above the next best, so float differences cannot flip it;
    with max_length, among the runs that short."""
    sums = sorted((total for _, _, total in runs(s, words, T, max_length)), reverse=True)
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
    else:
        main()
