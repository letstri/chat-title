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
Training starts from scratch.
The export writes model/title.bin (SPEC.md), model/fixtures.json (what the int8 model titles a
few messages, which every runtime's tests check), and the copies the runtimes ship.
"""
import base64, glob, json, os, random, struct, sys, zlib
import numpy as np
import torch, torch.nn as nn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python", "chat_title"))
from features import tokens, words, features, render, best_run, runs, says, secret, cost, negates, build_tables, pack_tables, ROWS, FEATURES, MAX_TOKENS, MAX_IMAGE_TOKENS, MAX_COST, MAX_SKIP, ROOMY
from sql import name, split

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
T = build_tables()
D, LAYERS = 64, 3
# How often training hides each feature of a word: its three hashes most, then the rest.
DROP = torch.tensor([0.5, 0.2, 0.2] + [0.05] * (FEATURES - 3))
torch.manual_seed(0); random.seed(0)


def fold(s):
    return ''.join(chr(T.lower.get(ord(c), ord(c))) for c in s)


def align(ws, title, limit):
    """The words of `ws` the teacher's title copied, as runs() gives them, or None if no title may
    be that: of the places that spell it, the one that leaves out the fewest words."""
    want, have = [fold(w[0]) for w in tokens(title, T)], [fold(w[0]) for w in ws]
    best = None
    for a in range(len(ws) if want else 0):
        if have[a] != want[0]: continue
        path = [a]
        for w in want[1:]:
            j = path[-1] + 1
            while limit is not None and limit < ROOMY and j < len(ws) and have[j] != w and j - path[-1] <= MAX_SKIP: j += 1
            if j >= len(ws) or have[j] != w: break
            path.append(j)
        if len(path) == len(want) and allowed(ws, path, limit) and (best is None or path[-1] - path[0] < best[-1] - best[0]): best = path
    return best


def allowed(ws, path, limit):
    """Whether runs() would give this title."""
    span = range(path[0], path[-1] + 1); out = [k for k in span if k not in path]
    if any(ws[k][5] != ws[path[0]][5] or secret(ws, k, T) for k in span) or sum(cost(ws[k], T) for k in path) > MAX_COST: return False
    if any(ws[k][4] or cost(ws[k], T) == 1 or negates(ws[k][0], T) for k in out) or any(ws[b][4] and b - a > 1 for a, b in zip(path, path[1:])): return False
    return len(out) <= (0 if limit is None or limit >= ROOMY else MAX_SKIP) and (limit is None or len(render(ws, path, T)) <= limit)


def rivals(ws, path, limit):
    """Titles to tell the teacher's from: every unbroken one, and a sample of those that leave
    words out. Each is (start, end, the words left out), the teacher's first."""
    out = {(path[0], path[-1] + 1, tuple(k for k in range(path[0], path[-1]) if k not in path))}
    first = list(out)
    for a in range(len(ws)):
        for b in range(a + 1, len(ws) + 1):
            p = list(range(a, b))
            if sum(cost(w, T) for w in ws[a:b]) > MAX_COST or ws[b - 1][5] != ws[a][5]: break
            if allowed(ws, p, limit): out.add((a, b, ()))
    if limit is not None:
        rnd = random.Random(len(ws))
        for _ in range(400):
            # Half of them near the teacher's, where the choice is hard.
            a = max(0, path[0] + rnd.randint(-2, 2)) if rnd.random() < 0.5 else rnd.randrange(len(ws))
            b = min(len(ws), a + rnd.randint(3, 10))
            if b - a < 3: continue
            gone = tuple(sorted(rnd.sample(range(a + 1, b - 1), min(b - a - 2, rnd.randint(1, MAX_SKIP)))))
            if allowed(ws, [k for k in range(a, b) if k not in gone], limit): out.add((a, b, gone))
    out.discard(first[0])
    return first + sorted(out)


def run_loss(s, rows):
    """Cross-entropy of the teacher's title among its rivals, by the sum of the scores
    best_run() decides by, so the ends of a title and what to leave out are learned too."""
    keep, skip = s[..., 0], s[..., 1]
    sums = torch.cat([torch.zeros(len(rows), 1), keep.cumsum(1)], 1)
    swap = torch.cat([skip - keep, torch.zeros(len(rows), 1)], 1)
    n = max(len(r[7]) for r in rows)
    at = torch.full((len(rows), n, 2 + MAX_SKIP), keep.shape[1]); off = torch.ones(len(rows), n, dtype=torch.bool)
    for i, r in enumerate(rows):
        t = torch.from_numpy(r[7]).long(); at[i, :len(t)] = torch.where(t < 0, keep.shape[1], t); off[i, :len(t)] = False
    total = sums.gather(1, at[..., 1]) - sums.gather(1, at[..., 0])
    for k in range(MAX_SKIP): total = total + swap.gather(1, at[..., 2 + k])
    return nn.functional.cross_entropy(total.masked_fill(off, -1e9), torch.zeros(len(rows), dtype=torch.long))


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
        s.out = nn.Linear(D, 2)

    def forward(s, idx, mask, drop=None):
        rows = s.emb[idx]
        if drop is not None: rows = rows.masked_fill(drop.unsqueeze(-1), 0)
        x = torch.tanh(rows.sum(2))
        for l in s.layers: x = nn.functional.dropout(l(x, mask), 0.1, s.training)
        return s.out(x)


def batch(rows):
    n = max(len(r[0]) for r in rows)
    idx = torch.zeros(len(rows), n, FEATURES, dtype=torch.long); y = torch.zeros(len(rows), n); m = torch.zeros(len(rows), n)
    for i, (f, k) in enumerate(rows):
        idx[i, :len(f)] = torch.tensor(f); y[i, :len(k)] = torch.tensor(k, dtype=torch.float); m[i, :len(f)] = 1
    return idx, y, m


def pick(s, words, limit):
    path = best_run(s[:, 0].tolist(), s[:, 1].tolist(), words, T, limit) or ()
    return [1 if i in path else 0 for i in range(len(words))]


def evaluate(model, rows):
    """Word F1 against the teacher, and the share of titles it matches exactly."""
    model.eval(); tp = fp = fn = exact = 0
    with torch.no_grad():
        for i in range(0, len(rows), 256):
            b = rows[i:i + 256]; idx, y, m = batch([(r[0], r[1]) for r in b])
            p = model(idx, m)
            for j, r in enumerate(b):
                k = pick(p[j, :len(r[1])], r[4], r[5].get('limit'))
                tp += sum(a and g for a, g in zip(k, r[1])); fp += sum(a and not g for a, g in zip(k, r[1])); fn += sum(g and not a for a, g in zip(k, r[1]))
                exact += k == r[1]
    model.train()
    pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return round(2 * pr * rc / max(pr + rc, 1e-9), 3), round(exact / max(len(rows), 1), 3)


def row(d):
    """(features, kept, text, title, words, row, images, rivals), or None when the words cannot make the title."""
    ws, limit = words(split(d['text'])[0], d.get('images', []), T), d.get('limit')
    path = align(ws, d['title'], limit)
    if path is None: return None
    r = np.array([(a, b) + gone + (-1,) * (MAX_SKIP - len(gone)) for a, b, gone in rivals(ws, path, limit)], dtype=np.int16)
    return features(ws, T, limit), [1 if i in path else 0 for i in range(len(ws))], d['text'], d['title'], ws, d, d.get('images', []), r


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
    for name in ['real', 'agents', 'synthl', 'lang', 'image_real', 'image_synth', 'short']:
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
    tests['up to 30 characters'] = [r for r in kinds['short'] if held_out(r) and r[5]['limit'] == 30]
    tests['other limits'] = [r for r in kinds['short'] if held_out(r) and r[5]['limit'] != 30]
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
    train += [r for r in kinds['short'] if not held_out(r)]
    model = Model()
    epochs, lr = 8, 6e-3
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
            loss = run_loss(s, rows) + 0.5 * (lossf(s[..., 0], y) * m).sum() / m.sum()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); average.update_parameters(model)
        print(f'epoch {ep + 1} loss {loss.item():.3f}', {k: evaluate(average.module, v)[0] for k, v in tests.items()}, flush=True)
    model = average.module
    quantize(model)
    print('int8:'); report(model, tests)
    torch.save(model.state_dict(), f'{data}/title.pt')
    export(model)


NAMES = ['emb'] + [f'layers.{l}.{n}' for l in range(LAYERS) for n in ['inf.weight', 'inf.bias', 'inb.weight', 'inb.bias', 'decf', 'decb', 'mix.weight', 'mix.bias']] + ['out.weight', 'out.bias']


def read_model(model, path):
    """Loads the weights of a title.bin (version 4, of this D and LAYERS) into `model`."""
    blob = open(path, 'rb').read()
    assert struct.unpack_from('<3I', blob, 4) == (4, D, LAYERS), 'not a model of this shape'
    at = 40
    at += 16 + 8 * sum(struct.unpack_from('<4I', blob, at))
    heads = [struct.unpack_from('<If', blob, at + 8 * i) for i in range(len(NAMES))]
    at += 8 * len(NAMES); sd = model.state_dict()
    for name, (n, sc) in zip(NAMES, heads):
        sd[name].copy_((torch.frombuffer(bytearray(blob[at:at + n]), dtype=torch.int8).float() * sc).view_as(sd[name]))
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
    head = struct.pack('<4s9I', b'CTTL', 4, D, LAYERS, ROWS, MAX_TOKENS, MAX_IMAGE_TOKENS, MAX_COST, MAX_SKIP, len(NAMES)) + tables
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
        # In halves: the Blood compiler refuses one constant of 400,000 elements ("inconsistent access input").
        half = (len(flat) + 1) // 2
        for part, values in [('A', flat[:half]), ('B', flat[half:])]:
            f.write(f'/// The tensors as int8, in the order title.blood reads them, half {part}.\n')
            f.write(f'pub const TITLE_WEIGHTS_{part}: [i8; {len(values)}] = [')
            for i in range(0, len(values), 64): f.write('\n    ' + ', '.join(map(str, values[i:i + 64])) + ',')
            f.write('\n]\n' + ('\n' if part == 'A' else ''))
    print('wrote model/title.bin', len(blob), 'bytes,', len(flat), 'weights')
    cases = []
    with torch.no_grad():
        for case in PARITY:
            text, images = case if isinstance(case, tuple) else (case, [])
            prose, statement = split(text)
            ws = words(prose, images, T)
            by_rule = statement and says(ws) < 2

            def scored(limit):
                return model(*batch([(features(ws, T, limit), [0] * len(ws))])[::2])[0].T.tolist() if ws else ([], [])

            def titled(s):
                named = by_rule and name(statement, s.get('max_length'))
                return named or limited(ws, scored(s.get('max_length')), s)

            def sure(s):
                return by_rule or margin(scored(s.get('max_length')), ws, s) >= 0.05

            cases.append({'text': text, 'images': images, 'title': titled({}), 'scores': [round(x, 4) for x in scored(None)[0]],
                          'settings': [{**s, 'title': titled(s)} for s in LIMITS if sure(s)]})
            if not sure({}): print('warning: a near tie in', repr(text))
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
    path = best_run(*sc, ws, T, **settings) if ws else None
    return render(ws, path, T) if path else ''


def blood_list(xs):
    return '[' + ', '.join(json.dumps(x, ensure_ascii=False) for x in xs) + ']'


def margin(sc, words, settings):
    """How far the best title's score is above the next best, so float differences cannot flip it,
    among the titles the settings allow."""
    least = settings.get('min_length') or 0
    found = [(min(length, least), total) for _, total, length in runs(*sc, words, T, settings.get('max_length'))]
    sums = sorted((total for reach, total in found if reach == max(f[0] for f in found)), reverse=True)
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
    'how many customers have never placed an order and what plan are they on?',
    'customers that don’t have orders are shown twice in the report table',
    "Why is this query so slow?\n\nSELECT * FROM orders o\nJOIN customers c ON c.id = o.customer_id\nWHERE o.created_at > now() - interval '30 days';",
    "SELECT c.country, SUM(p.amount) FROM payments p JOIN customers c ON c.id = p.customer_id WHERE p.status = 'paid' GROUP BY c.country",
    'ALTER TABLE public."users" ADD COLUMN deleted_at timestamptz;',
    'чому `select * from events where id = 1` займає 4 секунди?',
    'connect to postgres://admin:hunter2@db.example.com/orders and list the tables',
    'my key sk-proj-a1B2c3D4e5F6g7H8 does not work, password: hunter2',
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
