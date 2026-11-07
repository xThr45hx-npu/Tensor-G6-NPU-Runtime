// json — small JSON DOM parser + string escaper (C). Enough for HTTP/MCP request and response bodies.
#pragma once
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef enum { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } jtype;
typedef struct jval jval;
struct jval { jtype t; double num; char *str; size_t slen; int n; char **keys; jval **items; const char *raw; size_t rawlen; };
jval *json_parse(const char *s, size_t len);            // NULL on error
void json_free(jval *v);
jval *json_get(const jval *obj, const char *key);       // object member or NULL
jval *json_at(const jval *arr, int i);                  // array item or NULL
const char *json_str(const jval *v, const char *dflt);  // string value or dflt
double json_num(const jval *v, double dflt);
// append s (len bytes, UTF-8) JSON-escaped with quotes to a malloc'd buffer (*buf, *n, *cap)
void json_put_str(char **buf, size_t *n, size_t *cap, const char *s, size_t len);
void json_put(char **buf, size_t *n, size_t *cap, const char *s, size_t len);
#ifdef __cplusplus
}
#endif
