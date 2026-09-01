# Document check — HW1_writeup.docx

Checked the write-up for the text artifacts that survive a copy out of HTML or a PDF. Results
below, so the file itself is left untouched.

## Nothing to fix

- **HTML-escaped apostrophes (`&#39;`)** — none present. Checked both the extracted text and
  the raw `word/document.xml`.
- **Broken `-O3` hyphen wrap** — none present. The one occurrence reads `compiled with -O3`,
  with no space after the hyphen.

## Optional, cosmetic

The document mixes two apostrophe characters. Two words use the curly typographic apostrophe
(U+2019) and two use the straight ASCII one:

| Word | Character | Section |
|---|---|---|
| patient’s | curly (U+2019) | 1, autoregressive models |
| tomorrow’s | curly (U+2019) | 1, autoregressive models |
| GPU's | straight (U+0027) | 3, CUDA matrix multiplication |
| profiler's | straight (U+0027) | 3, CUDA matrix multiplication |

To make it uniform, in Word use Find and Replace:

- Find `GPU's` → replace with `GPU’s`
- Find `profiler's` → replace with `profiler’s`

With AutoFormat's "straight quotes with smart quotes" option on, typing the replacement gives
the curly character automatically. This changes no wording, no numbers and no section content.
