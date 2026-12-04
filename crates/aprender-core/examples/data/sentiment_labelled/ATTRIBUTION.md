# Sentiment Labelled Sentences

The three `*_labelled.txt` files in this directory are the "Sentiment Labelled Sentences"
data set, unchanged.

- Source: UCI Machine Learning Repository,
  <https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences>
- Licence: Creative Commons Attribution 4.0 International (CC BY 4.0),
  <https://creativecommons.org/licenses/by/4.0/>, as stated on the source page (read 2026-12-01).
- Citation: Kotzias, D., Denil, M., de Freitas, N., Smyth, P. "From Group to Individual
  Labels using Deep Features". KDD 2015.
- Archive: `sentiment+labelled+sentences.zip`, 84,188 bytes, sha256
  `afc26626d710899948693e1a61405dce197f57ffa719fa1130d346b4cc095343`.

## Format

One sentence per line: `sentence<TAB>score`, where the score is `1` (positive) or `0`
(negative). Each file has 500 positive and 500 negative lines:

| File | From | Lines |
|---|---|---|
| `amazon_cells_labelled.txt` | amazon.com product reviews | 1,000 |
| `imdb_labelled.txt` | imdb.com film reviews | 1,000 |
| `yelp_labelled.txt` | yelp.com restaurant reviews | 1,000 |

`imdb_labelled.txt` holds U+0085 characters inside some sentences. Lines end with `\n`
only, so split on `\n`.

## Use here

`examples/tiny_sentiment.rs` trains `examples/data/tiny_sentiment.apr` from these files
(every fifth line held out). The model is a derived work and carries this attribution in
its metadata (`training.source`).
