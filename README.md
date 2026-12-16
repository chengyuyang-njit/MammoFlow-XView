# MammoFlow-XView paper code

This package accompanies *Cross-View Correspondence in Mammography: Learned
Breast Pairing and Geometry-Based Lesion Matching*. It contains the XView
implementation and training code, the three retrieval evaluations, fixed
seed-42 checkpoints, aggregate result JSON files, and the LLNCS source.

## Setup

From the directory containing this README, with Python 3.10 or later:

```sh
python -m pip install -e . -r requirements-paper.txt
python -m pytest -q
```

Install a matching CUDA-enabled PyTorch and torchvision build for your
system to run the VinDr-Mammo validation script. It uses CUDA directly.
The external whole-breast script can also run on CPU.

## Inputs

Obtain VinDr-Mammo and CBIS-DDSM separately. This package contains no images
or patient-level manifests. The fixed VinDr protocol uses these files
under `data/`: `vindr_pairs.csv`, `vindr_candidate_pairs.csv`,
`vindr_profiles.csv`, and `vindr_official_emd_cache.csv`. Rebuilding
the scorer uses `vindr_scorer_pairs.csv`. The manifest image paths must
point to accessible preprocessed mammograms. The supplied build, mining,
and EMD refinement scripts expose their inputs with `--help`.

For external whole-breast retrieval, use the CBIS-DDSM mass test workset
CSV and the directory containing the corresponding native-bit-depth PNGs.
The CSV needs the columns `name`, `view`, `patient_id`, `side`,
and `breast density`. Each PNG filename must be its row's `name` plus
`.png`. Use the same prepared worksets, candidate manifests and
checkpoint files to reproduce the published numbers.

The lesion script expects the prepared CBIS-DDSM data under
`../semantic-mammo/data`, relative to this directory. It reads
`cbis_ddsm_raw/lists/mass_case_description_{train,test}_set.csv`,
the original DICOM files under `cbis_ddsm_raw/{data,retry,retry2}/`,
and `cbis_ddsm_workset/` with lesion images, masks and crop metadata.
See the path constants and readers in the two CBIS-DDSM lesion scripts
for the workset layout.

## Run the evaluations

The original scripts create their result JSON files with exclusive write
mode. Move the supplied copies of those JSON files out of `reports/`
before rerunning. The copies in the archive preserve the original results.

```sh
python scripts/probe_vindr_global_retrieval.py

python scripts/probe_vindr_hard_retrieval.py   --external-manifest /path/to/cbis-mass-test.csv   --external-images /path/to/native-depth-pngs   --external-match-area --external-native-depth --external-native-area

python scripts/probe_cbis_multilesion_leave_patient_out.py --joint-assignment
```

The table's best Top-1 accuracies are 74.6% for VinDr-Mammo validation,
49.6% for external CBIS-DDSM whole-breast retrieval, and 63.0% for
patient-averaged same-breast lesion retrieval. The provided reports also
record the paired bootstrap intervals.

To retrain the paired model with the original training settings:

```sh
python scripts/train_scorer.py --pairs data/vindr_scorer_pairs.csv   --output runs/scorer/retrained_seed42 --epochs 30 --batch-size 16   --size 384 --seed 42 --ablation pair
```

The upstream MammoFlow alignment code is included with its MIT license.
