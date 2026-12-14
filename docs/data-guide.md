# Working with FLIP2 data

[Back to the repository overview](../README.md)

Use the [project website](https://flip.protein.properties/) for interactive dataset
descriptions and the [Zenodo record](https://doi.org/10.5281/zenodo.18433203) for the
archived release. FLIP2 files are hosted separately from this repository's legacy `splits/`.

## Download a split

Each link below downloads a gzip-compressed CSV. Filenames match the website release.
Read the [split definitions](https://flip.protein.properties/#splits) and dataset
provenance before interpreting results; different datasets have different target scales.

| Dataset | Split files |
| --- | --- |
| Amylase | [one_to_many](https://flip.protein.properties/assets/splits/amylase/one_to_many.csv.gz), [close_to_far](https://flip.protein.properties/assets/splits/amylase/close_to_far.csv.gz), [far_to_close](https://flip.protein.properties/assets/splits/amylase/far_to_close.csv.gz), [by_mutation](https://flip.protein.properties/assets/splits/amylase/by_mutation.csv.gz) |
| IRED | [two_to_many](https://flip.protein.properties/assets/splits/ired/two_to_many.csv.gz) |
| NucB | [two_to_many](https://flip.protein.properties/assets/splits/nucb/two_to_many.csv.gz) |
| TrpB | [one_to_many](https://flip.protein.properties/assets/splits/trpb/one_to_many.csv.gz), [two_to_many](https://flip.protein.properties/assets/splits/trpb/two_to_many.csv.gz), [by_position](https://flip.protein.properties/assets/splits/trpb/by_position.csv.gz) |
| Hydro | [three_to_many](https://flip.protein.properties/assets/splits/hydro/three_to_many.csv.gz), [low_to_high](https://flip.protein.properties/assets/splits/hydro/low_to_high.csv.gz), [to_P06241](https://flip.protein.properties/assets/splits/hydro/to_P06241.csv.gz), [to_P0A9X9](https://flip.protein.properties/assets/splits/hydro/to_P0A9X9.csv.gz), [to_P01053](https://flip.protein.properties/assets/splits/hydro/to_P01053.csv.gz) |
| Rhomax | [by_wild_type](https://flip.protein.properties/assets/splits/rhomax/by_wild_type.csv.gz) |
| PDZ3 | [single_to_double](https://flip.protein.properties/assets/splits/pdz3/single_to_double.csv.gz) |

## CSV schema and validation rows

| Column | Meaning |
| --- | --- |
| `sequence` | Amino acid sequence supplied to the model |
| `target` | Experimental target value; may be continuous or binned |
| `set` | Partition label, such as `train`, `test`, or `validation` |
| `validation` | Boolean flag identifying held-out validation rows |

**A row with `set=train` can still be a validation example.** Exclude rows marked
`validation=True` from training. The [quick-start example](../README.md#quick-start)
handles both the flag and an explicit `set=validation` label.

Fit preprocessing and model parameters on training data only. Use validation data for
model selection, and reserve test data for final evaluation. Do not replace a published
split with a random split when reporting benchmark comparisons.

For a local copy of a CSV, pandas can decompress it directly:

```python
import pandas as pd

df = pd.read_csv("one_to_many.csv.gz")
```

The website also documents [FASTA metadata](https://flip.protein.properties/#data-formats)
for sequence-based workflows. Check the actual header format of the chosen release.

## Reporting an experiment

Record the dataset and split filename, release URL or archive version, download date,
file checksum, random seeds, preprocessing, and model configuration. Report partition
sizes after filtering and the evaluation metric used for that task. For paper comparisons,
follow the paper's task-specific protocol and cite the source experimental dataset.

## Research code

The scripts preserve the research workflows used for data preparation and baselines.
They are useful starting points, but do not yet form a single portable installation:

- [`setup.py`](../setup.py) currently lists `helpers` packages, while the checked-in
  utility code lives under `flip/`. The root environment includes an editable install
  of that package. Use the standalone data-loading example above to begin exploring data.
- [`baselines/README.md`](../baselines/README.md) documents the original FLIP baseline
  workflow. Its model and split list should not be read as the FLIP2 experiment matrix.
- Scripts such as [`linear_models.py`](../baselines/linear_models.py) reference
  experiment-specific filesystem paths and additional dependencies such as
  `sequence_models`. Inspect and adapt these paths before running an experiment.
- [`collect_splits/`](../collect_splits/) contains preprocessing scripts and notebooks;
  raw source data and local paths may be required to regenerate splits.

Use the released files for benchmark evaluation, and the
[paper](https://doi.org/10.64898/2026.02.23.707496) and
[results page](https://flip.protein.properties/#performance) for the FLIP2 methods and results.

## Audit a released split and run a small CPU example

[`baselines/released_split.py`](../baselines/released_split.py) accepts a local CSV or
CSV.gz without installing FLIP or downloading embeddings. It validates the core schema,
finite targets, partition labels and validation flags, and writes a JSON report containing
the source you supply, file-byte SHA-256, script SHA-256, dependency versions, effective
partition sizes, target ranges, and exact sequence overlaps. Empty validation flags mean
false; explicit `set=validation` rows are held out even when their flag is false. A test
row flagged as validation is rejected as ambiguous. Overlaps are informational: whether
an overlap is appropriate depends on the task. The tool never removes or reassigns rows.

```bash
python -m pip install numpy pandas scipy scikit-learn
curl -L https://flip.protein.properties/assets/splits/amylase/one_to_many.csv.gz \
  -o one_to_many.csv.gz
python baselines/released_split.py one_to_many.csv.gz \
  --source https://flip.protein.properties/assets/splits/amylase/one_to_many.csv.gz \
  --output amylase_report.json --ridge --alpha 10 \
  --predictions amylase_predictions.csv
```

Omit `--ridge` for an audit requiring only NumPy and pandas. If a release includes a
mutation-count column, `--mutation-column COLUMN` reports its distribution by effective
partition. The tool does not infer wild types, mutation counts, family relationships or
whether a named extrapolation split implements its intended direction. Inspect those
against the task definition and source data before interpreting scores. For example,
[issue #28](https://github.com/J-SNACKKB/FLIP/issues/28) reports a direction concern for
Amylase `one_to_many`; this command evaluates the supplied assignments without correcting
them. Record download date and archive version alongside the report; gzip recompression
can change the file-byte checksum even if decoded CSV content is identical.

The optional example uses 20 amino acid fractions and ridge with a fixed positive alpha
(default 10), SVD solver, and target standardization fitted only on effective training
rows. It is deterministic and uses no random seed. Predictions and MSE are reported in
original target scale (MSE has squared target units). Validation and test scores use full precision Spearman and NDCG
with each evaluated partition's minimum subtracted from its targets, matching the
relevance convention in `linear_models.py`; ties use scikit-learn's averaging. Undefined
rank metrics are JSON `null` with a reason, including constant targets or fewer than two
rows. A constant prediction can still have a defined tie-averaged NDCG. No hyperparameter
selection uses the test set.

Composition discards residue positions and interactions. This is an educational CPU
baseline, **not a reproduction of the paper's position-wise one-hot ridge results or a
leaderboard submission**. It supports single sequences of the 20 canonical uppercase
amino acids; it rejects ambiguous residues and paired PDZ3 inputs rather than silently
changing their encoding. Audit-only mode can inspect those inputs. Interpret targets
using the assay: NucB uses ordered activity bins, Rhomax predicts wavelength, and PDZ3
measures domain–peptide binding. These are not clinical outcomes or therapeutic efficacy.
Preserve the dataset's source attribution and license when sharing data or results.

Focused checks (synthetic fixtures, no download required):

```bash
python -m pip install pytest
python -m pytest baselines/tests/test_released_split.py -q
```
