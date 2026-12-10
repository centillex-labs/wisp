# Strings, Comparisons & File I/O

Wisp represents text as immutable UTF-8 strings (`Value::Str`). There is no separate `char` type — single characters are 1-character UTF-8 strings or numeric Unicode code points via `utf8_codepoints(s)`.

---

## 1. String Comparison Operators & Functions

All six relational operators work directly on strings (lexicographical UTF-8 order):

```wisp
assert('alpha' == 'alpha' && 'alpha' != 'beta');
assert('alpha' < 'beta' && 'alpha' <= 'alpha');
assert('beta' > 'alpha' && 'beta' >= 'beta');
```

| Function | Description |
| --- | --- |
| `strcmp(a, b)` | Exact equality (`bool`) |
| `strcmpi(a, b)` | Case-insensitive equality (`bool`, Unicode-aware) |
| `strncmp(a, b, n)` | Compare first `n` Unicode characters (`bool`) |
| `strncmpi(a, b, n)` | Case-insensitive compare of first `n` Unicode characters (`bool`) |
| `strorder(a, b)` | Lexicographical order (`-1`, `0`, or `+1`) |

---

## 2. String Manipulation & Matching

| Function | Description |
| --- | --- |
| `lower(s)` / `upper(s)` | Unicode lowercase / uppercase |
| `strtrim(s)` | Strip leading and trailing whitespace |
| `strlen(s)` | Number of Unicode scalar values (`strlen('สวัสดี') == 6`) |
| `substr(s, start, [len])` | 0-based Unicode character slice (negative `start` counts from end) |
| `strsplit(s, [delim])` | Split by `delim` (or whitespace if omitted; `''` splits into characters) -> cell of strings |
| `strjoin(cell, [delim])` | Join cell array of strings with `delim` (default `' '`) |
| `strfind(s, sub)` | 0-based character indices of all (including overlapping) occurrences of `sub` |
| `contains(s, sub)` | `true` if `s` contains `sub` |
| `startsWith(s, prefix)` / `endsWith(s, suffix)` | Prefix / suffix checks |
| `strrep(s, old, new)` | Replace all occurrences of `old` with `new` |
| `strcat(a, b, ...)` | Concatenate strings |
| `strrepeat(s, n)` | Repeat `s` `n` times (useful for ASCII bar charts & alignment) |
| `strmatch_glob(s, pattern)` | Wildcard glob matching supporting `*` and `?` |
| `str_between(s, start_marker, end_marker)` | Extract substring between first `start_marker` and next `end_marker` |
| `str2double(s)` | Parse string to `f64` (`NaN` if invalid) |
| `num2str(x)` / `sprintf(fmt, ...)` | Format numbers and values into strings |
| `utf8_codepoints(s)` | Row vector of Unicode code points (`utf8_codepoints('Aก你') == [65, 3585, 20320]`) |

Example parsing a GGUF tensor name:

```wisp
name = 'blk.39.ffn_down_shexp.weight';
assert(strmatch_glob(name, 'blk.*.ffn_down_shexp.*'));
layer = str2double(str_between(name, 'blk.', '.ffn'));
assert(layer == 39);
```

---

## 3. Structured & Plain-Text File I/O

All file I/O functions create parent directories automatically on write and require zero external tools.

### JSON & JSONL
- `json_read(path)` — parses JSON into Wisp structs, cells, arrays, booleans, numbers, and strings.
- `json_write(path, value)` — writes any Wisp value as pretty-printed JSON.
- `jsonl_read(path)` — reads `.jsonl` into a cell array of parsed values.
- `jsonl_write(path, cell_of_values)` — writes a cell array as compact `.jsonl` (one line per item).

### NumPy `.npy`
- `npy_read(path)` — reads NumPy `.npy` v1.0–v3.0 (`<f4`, `<f8`, `<f2`, `<i4`, `<i8`, `<u4`, `<u8`, `|u1`, `|i1`; handles both C and Fortran order).
- `npy_write(path, X, ['type', 'F32'|'F64'])` — writes `.npy` v1.0, returning `{bytes, sha256}`.

### Plain Text & Checksums
- `readtext(path)` / `writetext(path, s)` — read/write an entire UTF-8 text file.
- `readlines(path)` / `writelines(path, cell_of_strs)` — read/write lines as a cell array of strings.
- `file_sha256(path)` — streaming SHA-256 hex digest (1 MiB buffer, safe on 20+ GB files).
- `isfile(path)` — returns `true` if `path` is an existing regular file.
