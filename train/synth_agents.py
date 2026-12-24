"""Synthetic first messages to database assistants and coding agents, in 40 languages:
synth_agents.py FROM TO OUT.jsonl. Rows are {"kind", "seed", "lang", "text"}."""
import concurrent.futures, json, random, subprocess, sys, tempfile

LANGS = ['Russian', 'Polish', 'Czech', 'German', 'Dutch', 'French', 'Spanish', 'Portuguese (Brazil)', 'Italian', 'Romanian',
         'Hungarian', 'Swedish', 'Finnish', 'Greek', 'Turkish', 'Arabic', 'Hebrew', 'Persian', 'Hindi', 'Bengali', 'Urdu', 'Tamil',
         'Chinese (Simplified)', 'Chinese (Traditional)', 'Japanese', 'Korean', 'Vietnamese', 'Thai', 'Indonesian', 'Malay',
         'Filipino', 'Swahili', 'Georgian', 'Armenian', 'Kazakh', 'Serbian', 'Bulgarian', 'Lithuanian']
WHO = {
    'db': 'the AI assistant inside a database client (Postgres, MySQL, ClickHouse, SQLite, MSSQL, MongoDB), which can read the schema and run queries',
    'agent': 'a coding agent (such as Claude Code, Codex, Cursor, Gemini CLI, Copilot or OpenCode) working in their repository',
}
WHAT = {
    'db': ['questions about business data (revenue, signups, churn, orders, top N, per month)', 'a pasted SQL query with a short question before or after it',
           'only a pasted SQL query, no other words', 'a pasted database error, with or without a question', 'a slow query, EXPLAIN output, indexes',
           'schema changes and migrations', 'finding bad data: duplicates, nulls, orphans', 'explaining tables, columns and relations', 'charts and reports',
           'updating, deleting or seeding rows', 'roles, permissions, locks, connections, backups', 'very short requests of 1 to 5 words', 'counts and "how many" questions'],
    'agent': ['bugs, with a pasted stack trace or log after a typed line', 'only a pasted error or log', 'features with several requirements', 'questions about how code works',
              'files given as @src/path.ts mentions or bare paths', 'GitHub issue or pull request URLs with a short request', 'refactoring, renames, dead code', 'tests and CI failures',
              'git: commits, rebases, conflicts, releases', 'a long brief with Markdown headings, bullets and rules', 'a pasted code block with a question', 'very short requests of 1 to 5 words',
              'dependencies, upgrades and config', 'design tweaks to a UI', 'a role line first ("You are a senior engineer...") and the task after it', 'planning or research with no code changes'],
}


def gen(seed):
    rnd = random.Random(seed)
    kind = ['db', 'agent'][seed % 2]
    lang = rnd.choice(['English'] * 14 + ['Ukrainian'] * 8 + [None] * 18) or LANGS[seed // 2 % len(LANGS)]
    what = '; '.join(rnd.sample(WHAT[kind], 4))
    p = f'''Write 25 different realistic FIRST messages that people send to {WHO[kind]}, each starting a new chat. The people write in {lang} the way they really do: casual, code and technical terms often in English. Spread them over these kinds: {what}. Vary the domain, the names, the tone (terse, polite with "could you please", rambling with the point at the end, typos, lowercase) and the length (2 to 120 words). Keep line breaks where people paste things. Reply with only a JSON array of strings.'''
    x = subprocess.run(['claude', '-p', '--model', 'haiku', '--tools', '', '--setting-sources', ''], input=p, capture_output=True, text=True, cwd=tempfile.gettempdir(), timeout=400).stdout
    return [{'kind': kind, 'seed': seed, 'lang': lang, 'text': m} for m in json.loads(x[x.find('['):x.rfind(']') + 1]) if isinstance(m, str)]


a, b, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
with open(out, 'a') as f, concurrent.futures.ThreadPoolExecutor(8) as pool:
    for job in concurrent.futures.as_completed([pool.submit(gen, s) for s in range(a, b)]):
        try: rows = job.result()
        except Exception as e: print('err', e, file=sys.stderr); continue
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')
        f.flush()
