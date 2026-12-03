# MADAR AI Benchmark

Public, standalone experiments in mathematical expression recognition. This repository contains no private application source, school records, pupil photographs, credentials, or production inference endpoint.

## Reproducible experiments

- Initial CPU smoke: eight generated printed expressions; official UniMERNet Tiny (OpenDataLab), public checkpoint pinned and verified by SHA-256. 5/8 presentation-normalized exact matches, 3 mismatches, no abstentions; process wall time 12 seconds, peak RSS 1,678,384 KiB. See [run](https://github.com/Omrihaithem/MADAR-AI-Benchmark/actions/runs/47066286062).
- Adaptive benchmark: 54 newly generated samples: 12 printed, 12 degraded versions of the same printed formulas, 20 isolated public handwritten digits, 10 programmatically composed powers using disjoint handwritten digit source indices. Three deterministic views of each image; compare direct inference to agreement with abstention. The 12 degraded images are correlated with their clean counterparts. The digit glyphs are 8×8 block-count images enlarged by interpolation, not original photographs; the composed powers are not genuine handwritten expressions. No claim of unseen training data, independent classroom validation or calibrated confidence.

The runner never uses answer labels in inference. Text metrics allow selected presentation aliases but do not use algebraic equivalence or silently change variable case. Candidate outputs may be wrong even if all views agree. This is a bounded research benchmark, not a hosted inference service, grading service, or release authorization. Standard public GitHub Actions runner only, no larger runner or paid service, no persistence of images or model files.

## Attribution

- UniMERNet: OpenDataLab, [source](https://github.com/opendatalab/UniMERNet), [paper](https://arxiv.org/abs/2404.15254), [Tiny checkpoint](https://huggingface.co/wanderkid/unimernet_tiny). Apache-2.0 upstream; model files are downloaded from their official source during the experiment.
- Alpaydin, E. & Kaynak, C. (1998). Optical Recognition of Handwritten Digits [Dataset]. UCI Machine Learning Repository. [DOI 10.24432/C50P49](https://doi.org/10.24432/C50P49). CC BY 4.0. Accessed via [scikit-learn load_digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html). Selected glyphs are inverted, enlarged, padded and arranged into experimental samples. Original dataset attribution retained; no pupil data.
