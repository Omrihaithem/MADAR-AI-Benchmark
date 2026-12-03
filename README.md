# MADAR AI Benchmark

Public, standalone experiments in mathematical expression recognition. This repository contains no private application source, school records, pupil photographs, credentials, or production inference endpoint.

## Reproducible experiments

- Initial CPU smoke: eight generated printed expressions; official UniMERNet Tiny (OpenDataLab), public checkpoint pinned and verified by SHA-256. 5/8 presentation-normalized exact matches, 3 mismatches, no abstentions; process wall time 12 seconds, peak RSS 1,678,384 KiB. See [run](https://github.com/Omrihaithem/MADAR-AI-Benchmark/actions/runs/47066286062).
- Adaptive benchmark: 54 newly generated samples: 12 printed, 12 degraded versions of the same printed formulas, 20 isolated public handwritten digits, 10 programmatically composed powers using disjoint handwritten digit source indices. Three deterministic views of each image; compare direct inference to agreement with abstention. The 12 degraded images are correlated with their clean counterparts. The digit glyphs are 8×8 block-count images enlarged by interpolation, not original photographs; the composed powers are not genuine handwritten expressions. No claim of unseen training data, independent classroom validation or calibrated confidence.

The runner never uses answer labels in inference. Text metrics allow selected presentation aliases but do not use algebraic equivalence or silently change variable case. Candidate outputs may be wrong even if all views agree. This is a bounded research benchmark, not a hosted inference service, grading service, or release authorization. Standard public GitHub Actions runner only, no larger runner or paid service, no persistence of images or model files.

## Attribution

- UniMERNet: OpenDataLab, [source](https://github.com/opendatalab/UniMERNet), [paper](https://arxiv.org/abs/2404.15254), [Tiny checkpoint](https://huggingface.co/wanderkid/unimernet_tiny). Apache-2.0 upstream; model files are downloaded from their official source during the experiment.
- Alpaydin, E. & Kaynak, C. (1998). Optical Recognition of Handwritten Digits [Dataset]. UCI Machine Learning Repository. [DOI 10.24432/C50P49](https://doi.org/10.24432/C50P49). CC BY 4.0. Accessed via [scikit-learn load_digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html). Selected glyphs are inverted, enlarged, padded and arranged into experimental samples. Original dataset attribution retained; no pupil data.

## Verified adaptive results (2026-12-03)

[Completed run](https://github.com/Omrihaithem/MADAR-AI-Benchmark/actions/runs/47067142461/job/144116945080): baseline 21 exact / 33 mismatches / 0 abstentions; three-view consensus 20 exact / 25 mismatches / 9 abstentions. Baseline vs consensus exact counts: printed 8/12 vs 8/12; degraded print 11/12 vs 10/12; public isolated handwritten digits 0/20 vs 0/20; composed handwritten powers 2/10 vs 2/10. Exact is under the frozen limited text normalization, not a visual or semantic metric. Some mismatches are presentation differences; many digit outputs are unrelated symbols. Total CPU process wall time 114.64 s, peak RSS 1,688,196 KiB. No demonstrated improvement in exact correct counts. Classroom release HOLD.

## Additional experiments launched

- [ONNX conversion and separate-process inference](https://github.com/Omrihaithem/MADAR-AI-Benchmark/actions/runs/47068459179): pinned Torvex Labs Apache-2.0 [exporter](https://github.com/torvexlabs/unimernet-onnx/tree/6596339e7c22f52d6407e699396cc670d1779e54), verified official Tiny checkpoint, reject missing weight keys, re-export rather than trust separately hosted binaries, compare on same 54 images. Conversion compatibility, memory and recognition results not yet verified. CPU ONNX is not a browser deployment test.
- [Official HWE test subset](https://github.com/Omrihaithem/MADAR-AI-Benchmark/actions/runs/47068647649): verified SHA-256 of official UniMER-Test archive revision 42a63d973b664ec993a6f0a067d70a02256ebfd5, deterministic 24-image sample from HWE, label mapping follows upstream test.py. HWE sources: CROHME and HME100K as described in [dataset card](https://huggingface.co/datasets/wanderkid/UniMER_Dataset); upstream declares Apache-2.0, preserve original source conditions. This is a test of authentic handwritten formula images from the model's published benchmark, not an independent local-school validation. The legacy generic scope string in adaptive evaluator describes synthetic data; HWE results are identified by group official-HWE. No pupil data or photos uploaded. Results pending at time of entry.
