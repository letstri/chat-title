#ifndef CT_SQL_H
#define CT_SQL_H
#include <stddef.h>

/* SQL in a message (SPEC.md): cut out of it, so the model reads what the person says, and named
 * by rule when the person says nothing. Mirrors python/chat_title/sql.py function by function. */

/* (what the person says, their first SQL statement or ""): every statement is cut out. Both
 * strings are malloc'd; the caller frees them. */
void ct_sql_split(const char *text, char **prose, char **statement);

/* A title for a statement: what it does and to what, the fullest form that fits max_length (a
 * value < 0 means no limit); an allocated "" when none. */
char *ct_sql_name(const char *statement, long max_length);

#endif
