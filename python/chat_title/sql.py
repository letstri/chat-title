"""SQL in a message (SPEC.md): cut out of it, so the model reads what the person says, and named by
rule when the person says nothing. js/index.js, rust/src/sql.rs and sql.blood mirror this file."""

VERBS = {'SELECT', 'INSERT', 'UPDATE', 'DELETE', 'CREATE', 'ALTER', 'DROP', 'TRUNCATE', 'WITH', 'EXPLAIN'}
KINDS = {'TABLE', 'INDEX', 'VIEW', 'FUNCTION', 'TRIGGER', 'TYPE', 'SCHEMA', 'DATABASE', 'SEQUENCE', 'ROLE', 'USER', 'POLICY', 'EXTENSION', 'PROCEDURE'}
# Words between a verb and what it acts on.
NOISE = {'OR', 'REPLACE', 'UNIQUE', 'TEMP', 'TEMPORARY', 'MATERIALIZED', 'CONCURRENTLY', 'IF', 'NOT', 'EXISTS', 'ONLY', 'INTO', 'FROM', 'COLUMN', 'IGNORE'}
# Words a line of a statement may start with.
STARTS = VERBS | {'FROM', 'WHERE', 'JOIN', 'LEFT', 'RIGHT', 'INNER', 'OUTER', 'FULL', 'CROSS', 'ON', 'AND', 'OR', 'GROUP', 'ORDER', 'HAVING', 'LIMIT', 'OFFSET', 'UNION',
                  'VALUES', 'SET', 'RETURNING', 'CASE', 'WHEN', 'THEN', 'ELSE', 'END', 'AS', 'USING', 'WINDOW', 'FETCH', 'BEGIN', 'COMMIT', 'EXCEPT', 'INTERSECT'}
SUMS = {'COUNT', 'SUM', 'AVG', 'MIN', 'MAX'}
# Functions with a FROM of their own.
FROMS = {'EXTRACT', 'SUBSTRING', 'TRIM', 'OVERLAY', 'POSITION'}
# What may come between EXPLAIN and its statement.
PLAN = {'ANALYZE', 'VERBOSE', 'BUFFERS', 'FORMAT', 'JSON', 'TEXT', 'QUERY', 'PLAN', 'ON', 'TRUE', '(', ')', ',', '='}
SYMBOLS = set('(),=;*<>_`"')


def upper(s):
    """ASCII only, so every runtime agrees."""
    return ''.join(chr(ord(c) - 32) if 'a' <= c <= 'z' else c for c in s)


def named(c):
    return c in '_$.' or 'a' <= c <= 'z' or 'A' <= c <= 'Z' or '0' <= c <= '9' or ord(c) > 127


def lex(s):
    """Names, numbers and `( ) , * = ;` of a statement, without its quotes, strings and comments."""
    out, i, n = [], 0, len(s)
    while i < n:
        c = s[i]
        if c == "'":
            i += 1
            while i < n and s[i] != "'": i += 1
            i += 1
        elif s[i:i + 2] == '--':
            while i < n and s[i] != '\n': i += 1
        elif c in '(),*=;':
            out.append(c); i += 1
        elif named(c):
            j = i
            # A quoted schema."table" is one name.
            while j < n and (named(s[j]) or (s[j] in '"`[]' and (s[j - 1] == '.' or s[j + 1:j + 2] == '.'))): j += 1
            out.append(''.join(x for x in s[i:j] if x not in '"`[]')); i = j
        else: i += 1
    return out


def statement(s, loud):
    """Whether `s`, cut from one of VERBS on, is SQL that name() can name. `loud` is whether that
    verb is in capitals; in small letters it could be prose, so `s` must also hold a symbol."""
    up = [upper(t) for t in lex(s[:600])]
    if up[:1] == ['EXPLAIN']:
        k = next((k for k, t in enumerate(up) if k and t not in PLAN), len(up))
        if up[k:k + 1] == ['EXPLAIN'] or up[k:k + 1] and up[k] not in VERBS: return False
        up = up[k:]
    if not up: return False
    verb, rest = up[0], up[1:]
    if verb == 'SELECT': ok = 'FROM' in rest
    elif verb in ('INSERT', 'DELETE'): ok = 'INTO' in rest[:2] or 'FROM' in rest[:2]
    elif verb == 'UPDATE': ok = 'SET' in rest[1:4]
    elif verb == 'WITH': ok = 'AS' in rest[1:3] and '(' in rest[2:5]
    elif verb == 'TRUNCATE': ok = loud or rest[:1] == ['TABLE']
    else:
        k = 0
        while k < len(rest) and rest[k] in NOISE: k += 1
        ok = k < len(rest) and rest[k] in KINDS
    return ok and (loud or any(c in SYMBOLS for c in s)) and name(s) != ''


def goes_on(line):
    """Whether a line after a statement's first is still part of it."""
    line = line.strip(' \t\r')
    if not line or line[-1] in '?？؟' or line.startswith('```'): return False
    ts = lex(line[:200])
    first = upper(ts[0]) if ts else ''
    return first in STARTS or not named(line[0]) or (ord(line[0]) < 128 and any(c in SYMBOLS for c in line))


def finish(text, a):
    """Where the statement that starts at `a` ends: after a `;`, before a dash or the backtick that
    closes it, or before the first line that is not SQL any more."""
    ticked = text[a - 1:a] == '`' and text[max(a - 3, 0):a] != '```'
    for k in range(a, len(text)):
        c = text[k]
        if c == ';': return k + 1
        if c == '—' or (c == '`' and ticked): return k
        if c == '\n':
            end = text.find('\n', k + 1)
            if not goes_on(text[k + 1:end if end >= 0 else len(text)]): return k
    return len(text)


def begin(text, k):
    """Where the first statement from `k` on starts, or the end of the text."""
    before = '\n'
    while k < len(text):
        if not named(text[k]):
            if text[k] not in ' \t\r': before = text[k]
            k += 1; continue
        e = k
        while e < len(text) and named(text[e]): e += 1
        word = text[k:e]; loud = word == upper(word)
        if upper(word) in VERBS and (loud or before in '\n:`?!.,') and statement(text[k:finish(text, k)], loud): return k
        before, k = 'a', e
    return len(text)


def split(text):
    """(what the person says, their first SQL statement or ''): every statement is cut out."""
    text, rest = text[:20000], text[20000:]
    said, first, k = '', '', 0
    while True:
        a = begin(text, k)
        said += text[k:a]
        if a == len(text): break
        k = finish(text, a)
        first = first or text[a:k]
        said += '\n'
    if first: said = '\n'.join(l for l in said.split('\n') if not l.strip(' \t\r').startswith('```'))
    return said + rest, first


def name(statement, max_length=None):
    """A title for a statement: what it does and to what, the fullest form that fits; '' when none."""
    ts = lex(statement); up = [upper(t) for t in ts]
    if up[:1] == ['EXPLAIN']:
        k = next((k for k in range(1, len(up)) if up[k] in VERBS), len(up))
        ts, up = ts[k:], up[k:]
    for form in forms(ts, up):
        if max_length is None or len(form) <= max_length: return form
    return ''


def forms(ts, up):
    if not ts: return []
    if up[0] in ('SELECT', 'WITH'): return selects(ts, up)
    k, head = 1, up[0]
    if up[0] in ('CREATE', 'ALTER', 'DROP'):
        while k < len(up) and up[k] not in KINDS: k += 1
        if k < len(up): head += ' ' + up[k]
        k += 1
    elif up[0] == 'INSERT': head = 'INSERT INTO'
    elif up[0] == 'DELETE': head = 'DELETE FROM'
    while k < len(up) and (up[k] in NOISE or up[k] == 'TABLE'): k += 1
    if k >= len(ts) or not named(ts[k][0]) or up[k] in ('ADD', 'DROP', 'ALTER', 'RENAME', 'SET'): return []
    what = last(ts[k]); out = [head + ' ' + what, what]
    rest = [t for t in range(k + 1, len(up)) if up[t] not in NOISE]
    if up[0] == 'UPDATE' and 'SET' in up and up.index('SET') + 1 < len(ts): out.insert(0, f'UPDATE {what} SET {last(ts[up.index("SET") + 1])}')
    if up[0] == 'ALTER' and len(rest) > 1 and up[rest[0]] in ('ADD', 'DROP', 'RENAME', 'ALTER') and named(ts[rest[1]][0]):
        out.insert(0, f'{head} {what} {up[rest[0]]} {last(ts[rest[1]])}')
    return out


def selects(ts, up):
    tables, ctes, calls, total, by = [], set(), [], '', ''
    for k, t in enumerate(up):
        after = ts[k + 1] if k + 1 < len(ts) else ''
        if t == '(': calls.append(up[k - 1] if k else '')
        elif t == ')': calls = calls[:-1]
        elif t == 'AS' and after == '(' and up[0] == 'WITH': ctes.add(up[k - 1])
        elif t in SUMS and after == '(' and not total:
            arg = ts[k + 2:k + 5]
            if arg[:1] == [')']: total = t + '()'
            elif len(arg) > 1 and arg[1] == ')': total = f'{t}({last(arg[0])})'
            elif len(arg) > 2 and upper(arg[0]) == 'DISTINCT' and arg[2] == ')': total = f'{t}(DISTINCT {last(arg[1])})'
            else: total = t
        elif t in ('FROM', 'JOIN') and after and named(after[0]) and upper(after) not in ('SELECT', 'LATERAL') and not (calls and calls[-1] in FROMS):
            tables.append(after)
        elif t == 'GROUP' and up[k + 1:k + 2] == ['BY'] and not by and k + 2 < len(ts) and named(ts[k + 2][0]) and not '0' <= ts[k + 2][0] <= '9' and ts[k + 3:k + 4] != ['(']:
            by = ' BY ' + last(ts[k + 2])
    seen = []
    for t in tables:
        if upper(t) not in ctes and last(t) not in seen: seen.append(last(t))
    if not seen: return []
    head = (total or 'SELECT') + ' FROM ' + seen[0]
    both = head + ', ' + seen[1] if len(seen) > 1 else head
    return [both + by, head + by, head, seen[0]]


def last(s):
    """The name itself, without its schema or table."""
    return s.strip('.').split('.')[-1] or s
