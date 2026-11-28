# Data: NSL-KDD

Source: M. Tavallaee, E. Bagheri, W. Lu, A. Ghorbani, "A Detailed Analysis of the KDD CUP 99 Data Set",
IEEE CISDA 2009. Originally distributed by the Canadian Institute for Cybersecurity, University of New
Brunswick (https://www.unb.ca/cic/datasets/nsl.html), which currently lists the dataset as unavailable.

The files are not committed to this repository. Get them with:

    bash scripts/get_data.sh

This downloads the original-format files from a public GitHub mirror and checks their md5 against
`checksums.md5`. Two independent mirrors (defcom17/NSL_KDD and jmnwong/NSL-KDD-Dataset) serve
byte-identical copies.

| File | Rows | Use |
|---|---|---|
| KDDTrain+.txt | 125,973 | training pool (we subsample) |
| KDDTest+.txt | 22,544 | main test set; 17 attack types not in training |
| KDDTest-21.txt | 11,850 | harder test subset (optional) |

Format: comma-separated, no header, 43 columns: 41 features, attack label, difficulty level.
The difficulty level is not a network feature and is never used as an input.

Do not use the Zenodo copy (record 17424143): its test file has binary labels only, no difficulty
column, and 306 `imap4` service values overwritten as `Attack4`.
