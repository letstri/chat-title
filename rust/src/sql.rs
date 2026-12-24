//! SQL in a message (SPEC.md): cut out of it, so the model reads what the person says, and named by
//! rule when the person says nothing. Mirrors python/chat_title/sql.py.

const VERBS: &[&str] = &["SELECT", "INSERT", "UPDATE", "DELETE", "CREATE", "ALTER", "DROP", "TRUNCATE", "WITH", "EXPLAIN"];
const KINDS: &[&str] = &["TABLE", "INDEX", "VIEW", "FUNCTION", "TRIGGER", "TYPE", "SCHEMA", "DATABASE", "SEQUENCE", "ROLE", "USER", "POLICY", "EXTENSION", "PROCEDURE"];
/// Words between a verb and what it acts on.
const NOISE: &[&str] = &["OR", "REPLACE", "UNIQUE", "TEMP", "TEMPORARY", "MATERIALIZED", "CONCURRENTLY", "IF", "NOT", "EXISTS", "ONLY", "INTO", "FROM", "COLUMN", "IGNORE"];
/// Words, besides VERBS, a line of a statement may start with.
const STARTS: &[&str] = &[
    "FROM", "WHERE", "JOIN", "LEFT", "RIGHT", "INNER", "OUTER", "FULL", "CROSS", "ON", "AND", "OR", "GROUP", "ORDER", "HAVING", "LIMIT", "OFFSET", "UNION", "VALUES", "SET", "RETURNING", "CASE",
    "WHEN", "THEN", "ELSE", "END", "AS", "USING", "WINDOW", "FETCH", "BEGIN", "COMMIT", "EXCEPT", "INTERSECT",
];
const SUMS: &[&str] = &["COUNT", "SUM", "AVG", "MIN", "MAX"];
/// Functions with a FROM of their own.
const FROMS: &[&str] = &["EXTRACT", "SUBSTRING", "TRIM", "OVERLAY", "POSITION"];
/// What may come between EXPLAIN and its statement.
const PLAN: &[&str] = &["ANALYZE", "VERBOSE", "BUFFERS", "FORMAT", "JSON", "TEXT", "QUERY", "PLAN", "ON", "TRUE", "(", ")", ",", "="];
const CHANGES: &[&str] = &["ADD", "DROP", "ALTER", "RENAME"];
const SYMBOLS: &str = "(),=;*<>_`\"";

fn is(set: &[&str], s: &str) -> bool {
    set.contains(&s)
}

/// ASCII only, so every runtime agrees.
fn upper(s: &str) -> String {
    s.to_ascii_uppercase()
}

fn named(c: char) -> bool {
    c == '_' || c == '$' || c == '.' || c.is_ascii_alphanumeric() || c as u32 > 127
}

fn symbol(s: &[char]) -> bool {
    s.iter().any(|&c| SYMBOLS.contains(c))
}

fn trim(mut s: &[char]) -> &[char] {
    while let [' ' | '\t' | '\r', rest @ ..] = s { s = rest; }
    while let [rest @ .., ' ' | '\t' | '\r'] = s { s = rest; }
    s
}

/// Names, numbers and `( ) , * = ;` of a statement, without its quotes, strings and comments.
fn lex(s: &[char]) -> Vec<String> {
    let quote = |c: char| "\"`[]".contains(c);
    let (mut out, mut i, n) = (Vec::new(), 0, s.len());
    while i < n {
        let c = s[i];
        if c == '\'' {
            i += 1;
            while i < n && s[i] != '\'' { i += 1; }
            i += 1;
        } else if c == '-' && s.get(i + 1) == Some(&'-') {
            while i < n && s[i] != '\n' { i += 1; }
        } else if "(),*=;".contains(c) {
            out.push(c.to_string());
            i += 1;
        } else if named(c) {
            let mut j = i;
            // A quoted schema."table" is one name.
            while j < n && (named(s[j]) || (quote(s[j]) && (s[j - 1] == '.' || s.get(j + 1) == Some(&'.')))) { j += 1; }
            out.push(s[i..j].iter().filter(|&&c| !quote(c)).collect());
            i = j;
        } else {
            i += 1;
        }
    }
    out
}

/// Whether `s`, cut from one of VERBS on, is SQL that name() can name. `loud` is whether that verb
/// is in capitals; in small letters it could be prose, so `s` must also hold a symbol.
fn statement(s: &[char], loud: bool) -> bool {
    let words: Vec<String> = lex(&s[..s.len().min(600)]).iter().map(|t| upper(t)).collect();
    let mut up: Vec<&str> = words.iter().map(|t| t.as_str()).collect();
    if up.first() == Some(&"EXPLAIN") {
        let Some(k) = (1..up.len()).find(|&k| !is(PLAN, up[k])) else { return false };
        if up[k] == "EXPLAIN" || !is(VERBS, up[k]) { return false; }
        up.drain(..k);
    }
    let Some((&verb, rest)) = up.split_first() else { return false };
    let among = |a: usize, b: usize, t: &str| rest.iter().take(b).skip(a).any(|&x| x == t);
    let ok = match verb {
        "SELECT" => rest.contains(&"FROM"),
        "INSERT" | "DELETE" => among(0, 2, "INTO") || among(0, 2, "FROM"),
        "UPDATE" => among(1, 4, "SET"),
        "WITH" => among(1, 3, "AS") && among(2, 5, "("),
        "TRUNCATE" => loud || rest.first() == Some(&"TABLE"),
        _ => rest.iter().find(|t| !is(NOISE, t)).is_some_and(|t| is(KINDS, t)),
    };
    ok && (loud || symbol(s)) && !title(&lex(s), None).is_empty()
}

/// Whether a line after a statement's first is still part of it.
fn goes_on(line: &[char]) -> bool {
    let line = trim(line);
    let (Some(&a), Some(&z)) = (line.first(), line.last()) else { return false };
    if matches!(z, '?' | '？' | '؟') || line.starts_with(&['`'; 3]) { return false; }
    let first = lex(&line[..line.len().min(200)]).first().map(|t| upper(t)).unwrap_or_default();
    is(VERBS, &first) || is(STARTS, &first) || !named(a) || (a.is_ascii() && symbol(line))
}

/// Where the statement that starts at `a` ends: after a `;`, before a dash or the backtick that
/// closes it, or before the first line that is not SQL any more.
fn finish(text: &[char], a: usize) -> usize {
    let ticked = a > 0 && text[a - 1] == '`' && text[a.saturating_sub(3)..a] != ['`'; 3];
    for k in a..text.len() {
        match text[k] {
            ';' => return k + 1,
            '—' => return k,
            '`' if ticked => return k,
            '\n' => {
                let end = text[k + 1..].iter().position(|&c| c == '\n').map_or(text.len(), |n| k + 1 + n);
                if !goes_on(&text[k + 1..end]) { return k; }
            }
            _ => {}
        }
    }
    text.len()
}

/// Where the first statement from `k` on starts, or the end of the text.
fn begin(text: &[char], mut k: usize) -> usize {
    let mut before = '\n';
    while k < text.len() {
        if !named(text[k]) {
            if !matches!(text[k], ' ' | '\t' | '\r') { before = text[k]; }
            k += 1;
            continue;
        }
        let mut e = k;
        while e < text.len() && named(text[e]) { e += 1; }
        // No verb is longer than eight letters, so a huge word is not copied.
        if e - k <= 8 {
            let word: String = text[k..e].iter().collect();
            let up = upper(&word);
            let loud = word == up;
            if is(VERBS, &up) && (loud || "\n:`?!.,".contains(before)) && statement(&text[k..finish(text, k)], loud) { return k; }
        }
        before = 'a';
        k = e;
    }
    text.len()
}

/// What the person says, and their first SQL statement or `""`: every statement is cut out.
pub fn split(all: &str) -> (String, String) {
    let cs: Vec<char> = all.chars().collect();
    let (text, rest) = cs.split_at(cs.len().min(20000));
    let (mut said, mut first, mut k) = (String::new(), String::new(), 0);
    loop {
        let a = begin(text, k);
        said.extend(&text[k..a]);
        if a == text.len() { break; }
        k = finish(text, a);
        if first.is_empty() { first = text[a..k].iter().collect(); }
        said.push('\n');
    }
    if !first.is_empty() {
        said = said.split('\n').filter(|l| !l.trim_start_matches([' ', '\t', '\r']).starts_with("```")).collect::<Vec<_>>().join("\n");
    }
    said.extend(rest);
    (said, first)
}

/// A title for a statement: what it does and to what, the fullest form that fits; `""` when none.
pub fn name(statement: &str, max_length: Option<usize>) -> String {
    title(&lex(&statement.chars().collect::<Vec<_>>()), max_length)
}

fn title(mut ts: &[String], max_length: Option<usize>) -> String {
    if ts.first().is_some_and(|t| upper(t) == "EXPLAIN") {
        let k = (1..ts.len()).find(|&k| is(VERBS, &upper(&ts[k]))).unwrap_or(ts.len());
        ts = &ts[k..];
    }
    let words: Vec<String> = ts.iter().map(|t| upper(t)).collect();
    let up: Vec<&str> = words.iter().map(|t| t.as_str()).collect();
    forms(ts, &up).into_iter().find(|f| max_length.is_none_or(|n| f.chars().count() <= n)).unwrap_or_default()
}

fn starts_named(s: &str) -> bool {
    s.chars().next().is_some_and(named)
}

fn forms(ts: &[String], up: &[&str]) -> Vec<String> {
    let Some(&verb) = up.first() else { return Vec::new() };
    if verb == "SELECT" || verb == "WITH" { return selects(ts, up); }
    let (mut k, mut head) = (1, verb.to_string());
    match verb {
        "CREATE" | "ALTER" | "DROP" => {
            while k < up.len() && !is(KINDS, up[k]) { k += 1; }
            if k < up.len() { head = format!("{head} {}", up[k]); }
            k += 1;
        }
        "INSERT" => head = "INSERT INTO".into(),
        "DELETE" => head = "DELETE FROM".into(),
        _ => {}
    }
    while k < up.len() && (is(NOISE, up[k]) || up[k] == "TABLE") { k += 1; }
    if k >= ts.len() || !starts_named(&ts[k]) || is(CHANGES, up[k]) || up[k] == "SET" { return Vec::new(); }
    let what = last(&ts[k]);
    let mut out = vec![format!("{head} {what}"), what.to_string()];
    let rest: Vec<usize> = (k + 1..up.len()).filter(|&t| !is(NOISE, up[t])).collect();
    if verb == "UPDATE" {
        if let Some(set) = up.iter().position(|&t| t == "SET").filter(|&s| s + 1 < ts.len()) { out.insert(0, format!("UPDATE {what} SET {}", last(&ts[set + 1]))); }
    }
    if verb == "ALTER" && rest.len() > 1 && is(CHANGES, up[rest[0]]) && starts_named(&ts[rest[1]]) {
        out.insert(0, format!("{head} {what} {} {}", up[rest[0]], last(&ts[rest[1]])));
    }
    out
}

fn selects(ts: &[String], up: &[&str]) -> Vec<String> {
    let (mut tables, mut ctes, mut calls): (Vec<&str>, Vec<&str>, Vec<&str>) = (Vec::new(), Vec::new(), Vec::new());
    let (mut total, mut by) = (String::new(), String::new());
    let at = |k: usize| ts.get(k).map_or("", |t| t.as_str());
    for (k, &t) in up.iter().enumerate() {
        let after = at(k + 1);
        if t == "(" {
            calls.push(if k > 0 { up[k - 1] } else { "" });
        } else if t == ")" {
            calls.pop();
        } else if t == "AS" && after == "(" && up[0] == "WITH" {
            ctes.push(up[k - 1]);
        } else if is(SUMS, t) && after == "(" && total.is_empty() {
            total = if at(k + 2) == ")" {
                format!("{t}()")
            } else if at(k + 3) == ")" {
                format!("{t}({})", last(at(k + 2)))
            } else if at(k + 4) == ")" && upper(at(k + 2)) == "DISTINCT" {
                format!("{t}(DISTINCT {})", last(at(k + 3)))
            } else {
                t.to_string()
            };
        } else if (t == "FROM" || t == "JOIN") && starts_named(after) && !is(&["SELECT", "LATERAL"], &upper(after)) && !calls.last().is_some_and(|c| is(FROMS, c)) {
            tables.push(after);
        } else if t == "GROUP" && at(k + 1).eq_ignore_ascii_case("BY") && by.is_empty() && starts_named(at(k + 2)) && !at(k + 2).starts_with(|c: char| c.is_ascii_digit()) && at(k + 3) != "(" {
            by = format!(" BY {}", last(at(k + 2)));
        }
    }
    let mut seen: Vec<&str> = Vec::new();
    for t in tables {
        if !ctes.contains(&upper(t).as_str()) && !seen.contains(&last(t)) { seen.push(last(t)); }
    }
    let Some(&table) = seen.first() else { return Vec::new() };
    let head = format!("{} FROM {table}", if total.is_empty() { "SELECT" } else { &total });
    let both = seen.get(1).map_or(head.clone(), |second| format!("{head}, {second}"));
    vec![both + &by, format!("{head}{by}"), head, table.to_string()]
}

/// The name itself, without its schema or table.
fn last(s: &str) -> &str {
    s.trim_matches('.').rsplit('.').next().filter(|t| !t.is_empty()).unwrap_or(s)
}
