# ICU collation order table (stringi / ICU)

`sctidy/_icu_han_order.py` is a generated table, not code: the order of the 27,584 CJK
Unified Ideographs (U+4E00..U+9FFF, U+3400..U+4DBF) under ICU root collation, as
returned by `stringr::str_sort(x, numeric = TRUE)` (stringr 1.6.0, MIT) in the R 4.6.2
reference environment. stringr calls stringi 1.8.9, which bundles ICU 78.3 (Unicode
17.0, CLDR root locale). The order is therefore data derived from the ICU/CLDR
collation tables. The regeneration command is in the module docstring.

- stringi 1.8.9 (CRAN), author Marek Gagolewski; `License: file LICENSE`
  (`stringi-DESCRIPTION`). `stringi-LICENSE` is the installed licence file: stringi's
  own code is BSD-3-Clause; its section "The ICU4C Library" reproduces the
  UNICODE LICENSE V3 that covers ICU and its data, the source of this table.
- No stringi, stringr or ICU code is copied; only the resulting order is stored.

The Unicode License V3 is a permissive licence that requires the copyright and
permission notice to accompany copies of the data; it is retained here. This notice
is not a legal opinion.
