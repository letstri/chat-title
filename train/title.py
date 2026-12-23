"""Trains the title model and exports it for every runtime.

  python title.py DATA_DIR               train, then export
  python title.py --export CHECKPOINT    export a trained checkpoint again

DATA_DIR holds teacher rows ({"text", "title"}, from label.py): real*.jsonl from corpus.py,
of which a sixth is held out as the test set, and synthl*.jsonl from synth.py and synth_like.py.
The export writes model/title.bin (SPEC.md), model/fixtures.json (what the int8 model titles a
few messages, which every runtime's tests check), and the copies the runtimes ship.
"""
import base64, glob, json, os, random, struct, sys
import torch, torch.nn as nn
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python", "chat_title"))
from features import tokens, features, render, ROWS, FEATURES, MAX_TOKENS, lower

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')

D, LAYERS, MAX_WORDS = 32, 2, 6
torch.manual_seed(0); random.seed(0)


def align(text, title):
    """Which tokens of `text` the teacher's title copied, in order, or None if it did not copy them."""
    toks = [''.join(chr(lower(ord(c))) for c in t[0]) for t in tokens(text)]
    keep, at = [0] * len(toks), 0
    for w in tokens(title):
        w = ''.join(chr(lower(ord(c))) for c in w[0])
        while at < len(toks) and toks[at] != w: at += 1
        if at == len(toks): return None
        keep[at] = 1; at += 1
    return keep if any(keep) else None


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


def pick(s):
    """The run of at most MAX_WORDS tokens whose logits add up highest (best_run in title.blood)."""
    best, top = (0, 1), s[0]
    for a in range(len(s)):
        total = 0.0
        for b in range(a, min(a + MAX_WORDS, len(s))):
            total += s[b]
            if total > top: top, best = total, (a, b + 1)
    return [1 if best[0] <= i < best[1] else 0 for i in range(len(s))]


def evaluate(model, rows):
    model.eval(); tp = fp = fn = exact = 0
    with torch.no_grad():
        for i in range(0, len(rows), 256):
            b = rows[i:i + 256]; idx, y, m = batch([(r[0], r[1]) for r in b])
            p = model(idx, m)
            for j, r in enumerate(b):
                k = pick(p[j, :len(r[1])].tolist())
                tp += sum(a and g for a, g in zip(k, r[1])); fp += sum(a and not g for a, g in zip(k, r[1])); fn += sum(g and not a for a, g in zip(k, r[1]))
                exact += k == r[1]
    model.train()
    pr, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return 2 * pr * rc / max(pr + rc, 1e-9), exact / len(rows)


def load(paths):
    rows, dropped = [], 0
    for p in paths:
        for line in open(p):
            d = json.loads(line)
            if not isinstance(d.get('title'), str): continue
            # Final prefixes later messages with its meter line; first messages never have one.
            if d['text'].startswith('[meter]'): d['text'] = d['text'].split('\n', 1)[-1]
            k = align(d['text'], d['title'])
            if k is None: dropped += 1; continue
            rows.append((features(d['text']), k, d['text'], d['title']))
    return rows, dropped


def main():
    data = sys.argv[1]
    real, dr = load(sorted(glob.glob(f'{data}/real*.jsonl')))
    synth, ds = load(sorted(glob.glob(f'{data}/synthl*.jsonl')))
    print(f'real {len(real)} (+{dr} not copied), synthetic {len(synth)} (+{ds})')
    random.shuffle(real)
    test = real[:len(real) // 6]; train = real[len(real) // 6:] + synth
    model = Model(); opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    epochs = 15
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=epochs * ((len(train) + 63) // 64))
    lossf = nn.BCEWithLogitsLoss(reduction='none', pos_weight=torch.tensor(3.0))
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
            print(f'epoch {ep + 1} loss {loss.item():.3f} test f1/exact {evaluate(model, test)} train {evaluate(model, train[:500])}')
    quantize(model)
    print(f'int8 test f1/exact {evaluate(model, test)}')
    model.eval()
    with torch.no_grad():
        for r in test[:25]:
            idx, _, m = batch([(r[0], r[1])])
            k = pick(model(idx, m)[0].tolist())
            print(f'{render(r[2], k)!r:45} teacher {r[3]!r:40} <- {r[2][:70]!r}')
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
    js/weights.js for JavaScript and python/chat_title/title.bin for Python."""
    sd = model.state_dict()
    q, scales = [], []
    for n in NAMES:
        t = sd[n].float().flatten(); sc = scale(t)
        q.append(torch.round(t / sc).clamp(-127, 127).to(torch.int8).numpy()); scales.append(sc)
    head = struct.pack('<4s7I', b'CTTL', 1, D, LAYERS, ROWS, MAX_TOKENS, MAX_WORDS, len(NAMES))
    head += b''.join(struct.pack('<If', len(t), sc) for t, sc in zip(q, scales))
    blob = head + b''.join(t.tobytes() for t in q)
    os.makedirs(f'{ROOT}/model', exist_ok=True)
    open(f'{ROOT}/model/title.bin', 'wb').write(blob)
    os.makedirs(f'{ROOT}/python/chat_title', exist_ok=True)
    open(f'{ROOT}/python/chat_title/title.bin', 'wb').write(blob)
    with open(f'{ROOT}/js/weights.js', 'w') as f:
        f.write('// Generated by train/title.py from model/title.bin. Do not edit.\n')
        f.write(f'export default "{base64.b64encode(blob).decode()}";\n')
    flat = [int(x) for t in q for x in t.tolist()]
    with open(f'{ROOT}/weights.blood', 'w') as f:
        f.write('namespace chat_title\n\n/// Generated by train/title.py from model/title.bin: the tensors as int8, in the order\n/// title.blood reads them, and one scale per tensor. Do not edit.\n')
        f.write(f'pub const TITLE_SCALES: [f32; {len(scales)}] = [{", ".join(repr(float(x)) for x in scales)}]\n\n')
        f.write(f'pub const TITLE_WEIGHTS: [i8; {len(flat)}] = [')
        for i in range(0, len(flat), 64): f.write('\n    ' + ', '.join(map(str, flat[i:i + 64])) + ',')
        f.write('\n]\n')
    print('wrote model/title.bin', len(blob), 'bytes,', len(flat), 'weights')
    cases = []
    with torch.no_grad():
        for text in PARITY:
            n = len(tokens(text))
            sc = model(*batch([(features(text), [0] * n)])[::2])[0].tolist() if n else []
            cases.append({'text': text, 'title': render(text, pick(sc)) if n else '', 'scores': [round(x, 4) for x in sc]})
            if n and margin(sc) < 0.05: print('warning: a near tie in', repr(text))
    json.dump(cases, open(f'{ROOT}/model/fixtures.json', 'w'), ensure_ascii=False, indent=1)
    with open(f'{ROOT}/title_tests.blood', 'w') as f:
        f.write('namespace chat_title\n\n// Generated by train/title.py from model/fixtures.json: what the int8 model in PyTorch\n// titles these messages, so the Blood inference is checked against it.\n\ntest "the title model matches its training" {\n')
        for c in cases: f.write(f'    assert of({json.dumps(c["text"], ensure_ascii=False)}) == {json.dumps(c["title"], ensure_ascii=False)}\n')
        f.write('}\n')


def margin(s):
    """How far the best run's score is above the next best, so float differences cannot flip it."""
    runs = sorted((sum(s[a:b]) for a in range(len(s)) for b in range(a + 1, min(a + MAX_WORDS, len(s)) + 1)), reverse=True)
    return runs[0] - runs[1] if len(runs) > 1 else 1.0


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
]


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[1] == '--export':
        m = Model(); m.load_state_dict(torch.load(sys.argv[2])); m.eval(); export(m)
    else:
        main()
