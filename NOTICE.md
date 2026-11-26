# Third-party notices

## OpenEQA

This repository is an independent evaluation harness for the OpenEQA benchmark.
It does not vendor the benchmark dataset or the upstream code base. The
following files are copied verbatim from
[facebookresearch/open-eqa](https://github.com/facebookresearch/open-eqa)
(MIT License, Copyright (c) Meta Platforms, Inc. and affiliates):

- `openeqa_eval/prompts/gpt4v.txt`
- `openeqa_eval/prompts/mmbench.txt`
- `openeqa_eval/prompts/mmbench-extra.txt`
- `openeqa_eval/prompts/blind-llm.txt`

The frame-sampling rule in `openeqa_eval/data.py:sample_indices` and the
LLM-Match protocol in `openeqa_eval/scoring.py` reproduce the behaviour of the
upstream baselines and `evaluate-predictions.py`.

## Dataset

The OpenEQA question/answer pairs (`data/open-eqa-v0.json`) and the episode
histories are released by Meta under the terms described in the upstream
repository. They are downloaded by the user, not redistributed here.

If you use this harness, please cite:

```bibtex
@inproceedings{majumdar2023openeqa,
  author={Arjun Majumdar, Anurag Ajay, Xiaohan Zhang, Pranav Putta, Sriram Yenamandra, Mikael Henaff, Sneha Silwal, Paul Mcvay, Oleksandr Maksymets, Sergio Arnaud, Karmesh Yadav, Qiyang Li, Ben Newman, Mohit Sharma, Vincent Berges, Shiqi Zhang, Pulkit Agrawal, Yonatan Bisk, Dhruv Batra, Mrinal Kalakrishnan, Franziska Meier, Chris Paxton, Sasha Sax, Aravind Rajeswaran},
  title={{OpenEQA: Embodied Question Answering in the Era of Foundation Models}},
  booktitle={{CVPR}},
  year={2024},
}
```
