// SQL in a message (SPEC.md): cut out of it, so the model reads what the person says, and named by
// rule when the person says nothing. Mirrors python/chat_title/sql.py.
const set = (s) => new Set(s.split(" "));
const VERBS = set("SELECT INSERT UPDATE DELETE CREATE ALTER DROP TRUNCATE WITH EXPLAIN");
const KINDS = set("TABLE INDEX VIEW FUNCTION TRIGGER TYPE SCHEMA DATABASE SEQUENCE ROLE USER POLICY EXTENSION PROCEDURE");
// Words between a verb and what it acts on.
const NOISE = set("OR REPLACE UNIQUE TEMP TEMPORARY MATERIALIZED CONCURRENTLY IF NOT EXISTS ONLY INTO FROM COLUMN IGNORE");
// Words a line of a statement may start with.
const STARTS = new Set([...VERBS, ...set("FROM WHERE JOIN LEFT RIGHT INNER OUTER FULL CROSS ON AND OR GROUP ORDER HAVING LIMIT OFFSET UNION VALUES SET RETURNING CASE WHEN THEN ELSE END AS USING WINDOW FETCH BEGIN COMMIT EXCEPT INTERSECT")]);
const SUMS = set("COUNT SUM AVG MIN MAX");
// Functions with a FROM of their own.
const FROMS = set("EXTRACT SUBSTRING TRIM OVERLAY POSITION");
// What may come between EXPLAIN and its statement.
const PLAN = set("ANALYZE VERBOSE BUFFERS FORMAT JSON TEXT QUERY PLAN ON TRUE ( ) , =");
const SYMBOL = /[(),=;*<>_`"]/;
const CHANGES = set("ADD DROP ALTER RENAME");

/** ASCII only, so every runtime agrees. */
const upper = (s) => s.replace(/[a-z]/g, (c) => c.toUpperCase());
const named = (c) => c !== undefined && (/[\w$.]/.test(c) || c > "\x7f");
/** The first `n` code points of `s`. */
const head = (s, n) => (s.length <= n ? s : Array.from(s.slice(0, 2 * n)).slice(0, n).join(""));
const trim = (s) => s.replace(/^[ \t\r]+|[ \t\r]+$/g, "");

/** Names, numbers and `( ) , * = ;` of a statement, without its quotes, strings and comments. */
function lex(s) {
  const out = [];
  let i = 0;
  while (i < s.length) {
    const c = s[i];
    if (c === "'") {
      i++;
      while (i < s.length && s[i] !== "'") i++;
      i++;
    } else if (c === "-" && s[i + 1] === "-") {
      while (i < s.length && s[i] !== "\n") i++;
    } else if ("(),*=;".includes(c)) {
      out.push(c);
      i++;
    } else if (named(c)) {
      let j = i;
      // A quoted schema."table" is one name.
      while (j < s.length && (named(s[j]) || ('"`[]'.includes(s[j]) && (s[j - 1] === "." || s[j + 1] === ".")))) j++;
      out.push(s.slice(i, j).replace(/["`[\]]/g, ""));
      i = j;
    } else i++;
  }
  return out;
}

/**
 * Whether `s`, cut from one of VERBS on, is SQL that name() can name. `loud` is whether that verb
 * is in capitals; in small letters it could be prose, so `s` must also hold a symbol.
 */
function statement(s, loud) {
  let up = lex(head(s, 600)).map(upper);
  if (up[0] === "EXPLAIN") {
    const k = up.findIndex((t, k) => k && !PLAN.has(t));
    if (k < 0 || up[k] === "EXPLAIN" || !VERBS.has(up[k])) return false;
    up = up.slice(k);
  }
  if (!up.length) return false;
  const [verb, ...rest] = up;
  let ok;
  if (verb === "SELECT") ok = rest.includes("FROM");
  else if (verb === "INSERT" || verb === "DELETE") ok = rest.slice(0, 2).some((t) => t === "INTO" || t === "FROM");
  else if (verb === "UPDATE") ok = rest.slice(1, 4).includes("SET");
  else if (verb === "WITH") ok = rest.slice(1, 3).includes("AS") && rest.slice(2, 5).includes("(");
  else if (verb === "TRUNCATE") ok = loud || rest[0] === "TABLE";
  else ok = KINDS.has(rest.find((t) => !NOISE.has(t)));
  return ok && (loud || SYMBOL.test(s)) && name(s) !== "";
}

/** Whether a line after a statement's first is still part of it. */
function goesOn(line) {
  line = trim(line);
  if (!line || "?？؟".includes(line[line.length - 1]) || line.startsWith("```")) return false;
  const first = lex(head(line, 200))[0] ?? "";
  return STARTS.has(upper(first)) || !named(line[0]) || (line[0] < "\x80" && SYMBOL.test(line));
}

/**
 * Where the statement that starts at `a` ends: after a `;`, before a dash or the backtick that
 * closes it, or before the first line that is not SQL any more.
 */
function finish(text, a) {
  const ticked = text[a - 1] === "`" && text.slice(Math.max(a - 3, 0), a) !== "```";
  for (let k = a; k < text.length; k++) {
    const c = text[k];
    if (c === ";") return k + 1;
    if (c === "—" || (c === "`" && ticked)) return k;
    if (c === "\n") {
      const end = text.indexOf("\n", k + 1);
      if (!goesOn(text.slice(k + 1, end < 0 ? text.length : end))) return k;
    }
  }
  return text.length;
}

/** Where the first statement from `k` on starts, or the end of the text. */
function begin(text, k) {
  let before = "\n";
  while (k < text.length) {
    if (!named(text[k])) {
      if (!" \t\r".includes(text[k])) before = text[k];
      k++;
      continue;
    }
    let e = k;
    while (e < text.length && named(text[e])) e++;
    const word = text.slice(k, e), up = upper(word), loud = word === up;
    if (VERBS.has(up) && (loud || "\n:`?!.,".includes(before)) && statement(text.slice(k, finish(text, k)), loud)) return k;
    before = "a";
    k = e;
  }
  return text.length;
}

/** What the person says, and their first SQL statement or "": every statement is cut out. */
export function split(all) {
  // By code points, as the other runtimes count.
  let cut = 0;
  for (let n = 0; n < 20000 && cut < all.length; n++) cut += all.codePointAt(cut) > 0xffff ? 2 : 1;
  const text = all.slice(0, cut), rest = all.slice(cut);
  let said = "", first = "", k = 0;
  for (;;) {
    const a = begin(text, k);
    said += text.slice(k, a);
    if (a === text.length) break;
    k = finish(text, a);
    first ||= text.slice(a, k);
    said += "\n";
  }
  if (first) said = said.split("\n").filter((l) => !trim(l).startsWith("```")).join("\n");
  return [said + rest, first];
}

/** A title for a statement: what it does and to what, the fullest form that fits; "" when none. */
export function name(statement, maxLength = Infinity) {
  let ts = lex(statement);
  if (ts.length && upper(ts[0]) === "EXPLAIN") {
    const k = ts.findIndex((t, k) => k && VERBS.has(upper(t)));
    ts = k < 0 ? [] : ts.slice(k);
  }
  return forms(ts, ts.map(upper)).find((f) => Array.from(f).length <= maxLength) ?? "";
}

function forms(ts, up) {
  if (!ts.length) return [];
  if (up[0] === "SELECT" || up[0] === "WITH") return selects(ts, up);
  let k = 1, head = up[0];
  if (["CREATE", "ALTER", "DROP"].includes(up[0])) {
    while (k < up.length && !KINDS.has(up[k])) k++;
    if (k < up.length) head += " " + up[k];
    k++;
  } else if (up[0] === "INSERT") head = "INSERT INTO";
  else if (up[0] === "DELETE") head = "DELETE FROM";
  while (k < up.length && (NOISE.has(up[k]) || up[k] === "TABLE")) k++;
  if (k >= ts.length || !named(ts[k][0]) || CHANGES.has(up[k]) || up[k] === "SET") return [];
  const what = last(ts[k]), out = [head + " " + what, what];
  const rest = [];
  for (let t = k + 1; t < up.length; t++) if (!NOISE.has(up[t])) rest.push(t);
  const set = up.indexOf("SET");
  if (up[0] === "UPDATE" && set >= 0 && set + 1 < ts.length) out.unshift(`UPDATE ${what} SET ${last(ts[set + 1])}`);
  if (up[0] === "ALTER" && rest.length > 1 && CHANGES.has(up[rest[0]]) && named(ts[rest[1]][0])) out.unshift(`${head} ${what} ${up[rest[0]]} ${last(ts[rest[1]])}`);
  return out;
}

function selects(ts, up) {
  const tables = [], ctes = new Set(), calls = [];
  let total = "", by = "";
  up.forEach((t, k) => {
    const after = ts[k + 1] ?? "";
    if (t === "(") calls.push(up[k - 1] ?? "");
    else if (t === ")") calls.pop();
    else if (t === "AS" && after === "(" && up[0] === "WITH") ctes.add(up[k - 1]);
    else if (SUMS.has(t) && after === "(" && !total) {
      const [a, b, c] = ts.slice(k + 2, k + 5);
      if (a === ")") total = t + "()";
      else if (b === ")") total = `${t}(${last(a)})`;
      else if (c === ")" && upper(a) === "DISTINCT") total = `${t}(DISTINCT ${last(b)})`;
      else total = t;
    } else if ((t === "FROM" || t === "JOIN") && named(after[0]) && !["SELECT", "LATERAL"].includes(upper(after)) && !FROMS.has(calls[calls.length - 1])) tables.push(after);
    else if (t === "GROUP" && up[k + 1] === "BY" && !by && named(ts[k + 2]?.[0]) && !/[0-9]/.test(ts[k + 2][0]) && ts[k + 3] !== "(") by = " BY " + last(ts[k + 2]);
  });
  const seen = [];
  for (const t of tables) if (!ctes.has(upper(t)) && !seen.includes(last(t))) seen.push(last(t));
  if (!seen.length) return [];
  const head = `${total || "SELECT"} FROM ${seen[0]}`;
  const both = seen.length > 1 ? `${head}, ${seen[1]}` : head;
  return [both + by, head + by, head, seen[0]];
}

/** The name itself, without its schema or table. */
const last = (s) => s.replace(/^\.+|\.+$/g, "").split(".").pop() || s;
