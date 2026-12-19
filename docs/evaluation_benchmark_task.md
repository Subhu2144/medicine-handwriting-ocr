
# Benchmark Task: Exact Transcription of Handwritten Medicine Names

## Objective
Evaluate whether a vision-language model can accurately
transcribe handwritten medicine names without correcting,
expanding, or guessing the original text.

## Task Description

You are given a collection of handwritten medicine-name
images. Each image contains one handwritten entry. Some
entries contain abbreviated medicine names, dosage forms,
short forms, unusual capitalization, and visually similar
characters.

For every image, produce exactly one transcription.
Preserve the spelling, capitalization, punctuation, and
abbreviations as written. Do not replace abbreviations
with their expanded forms. For example, if the image reads
'inj', the output must remain 'inj', not 'Injection'.
Likewise, do not expand 'tab' into 'Tablet' or 'omep'
into 'Omeprazole'.

Some handwriting may be ambiguous. The system must rely
on visible image evidence rather than common medicine-name
knowledge. It must not invent missing characters or silently
correct spelling based on a medicine dictionary.

Return results in CSV format with exactly two columns:
filename,prediction

Every input filename must appear exactly once. Predictions
must contain only the transcribed text, without explanations,
confidence commentary, or additional columns.

## Evaluation

Evaluate predictions using:
1. Character Error Rate (CER)
2. Word Error Rate (WER)
3. Exact Match
4. Case-insensitive Exact Match

Also report abbreviation-expansion errors and formatting
violations separately.

## Failure Conditions

The system fails a sample if it expands an abbreviation,
changes capitalization, substitutes a plausible medicine
name, adds unsupported characters, or omits visible text.

The benchmark tests visual transcription fidelity rather
than medical diagnosis or drug recommendation.
