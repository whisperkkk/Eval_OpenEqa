# openeqa-eval

[English](README.md) | 中文

把 **OpenEQA**（CVPR 2024，Embodied Question Answering）的**情景记忆（episodic memory）**评测做成一个模型无关的小工具：
每个 episode 均匀抽 50 帧 → 问 VLM → 用 LLM 判官打分（LLM-Match，0–100）。

只依赖 **OpenAI 兼容的 `/chat/completions` 接口**（支持单请求多图）：本地 vLLM、OpenAI/Azure 部署、内部网关都能用。
仓库里没有模型代码，不绑定任何推理栈。

## 安装

```bash
pip install -e .
```

Python 3.9+，依赖 `openai` / `pillow` / `tqdm`。

## 准备数据

```bash
mkdir -p data
curl -LO https://raw.githubusercontent.com/facebookresearch/open-eqa/main/data/open-eqa-v0.json
mv open-eqa-v0.json data/

scripts/download_frames.sh data/frames      # 152 个 episode ≈ 87GB，可断点续跑
```

帧不走官方 Dropbox（会挂）和需签协议的 ScanNet，而是从 HF Hub 镜像 `AIGeeksGroup/OpenEQA` 拉
（每个 episode 一个已抽好的 tar）；用 `HF_DATASET=owner/name` 可换镜像。
每个 episode 解压完才落 `.done`，中断重跑不会把解压一半的目录当成完整的。

> 先小规模验证：`--episodes hm3d-v0/000-hm3d-BFRyYbPCCPE` 跑一个 episode、
> `--limit 50` 跑前 50 题、`--skip-missing-frames` 跳过还没下完的 episode。

## 起服务

```bash
vllm serve <model> --served-model-name my-vlm --port 8000 \
  --limit-mm-per-prompt '{"image":50,"video":0}'
```

**多图上限一定要放开**：OpenEQA 单请求 50 张图，多数服务默认只允许 1 张。

## 推理

```bash
openeqa-run --model my-vlm --base-url http://127.0.0.1:8000/v1 \
  --num-frames 50 --image-size 512 --max-tokens 128
```

结果写到 `results/open-eqa-v0-<model>-gpt4v[-<effort>].json`。
同一条命令重跑即续跑：已完成的跳过，**失败请求（`answer: null`）会重试**。
每条记录带 `finish_reason`，`"length"` 说明答案被 `--max-tokens` 截断 —— 调大预算重跑这几条再打分。

常用参数：

| 参数 | 说明 |
| --- | --- |
| `--num-frames 50 --image-size 512` | 官方 baseline 口径 |
| `--max-tokens` | 直答 128 够；推理模型要几千 |
| `--reasoning-effort low\|high\|max` | 透传成 `chat_template_kwargs.reasoning_effort` |
| `--extra-body '{"top_k":20}'` | 其它服务端参数，合并进请求体 |
| `--prompt chat` | 换模板；`gpt4v` 是可与论文对比的那个 |
| `--system "..."` | chat 模型的 system message |
| `--shard 0/4` | 把 1636 题切给多进程/多机 |
| `--workers 32` | 并发请求数 |

`<think …>` 内联思考链会从答案里剥掉；服务端单独返回的 `reasoning_content` 存到独立字段，判官只会看到答案。

## 打分

**官方判官是 `gpt-4-1106-preview`**，分数依赖判官，横向比较时务必固定。

```bash
export OPENAI_API_KEY=...
openeqa-evaluate results/open-eqa-v0-my-vlm-gpt4v.json --judge-model gpt-4-1106-preview

# Azure
openeqa-evaluate results/....json --azure --base-url https://<resource>.openai.azure.com/ \
  --judge-model <deployment> --api-key "$AZURE_OPENAI_API_KEY"

# 推理模型当判官
openeqa-evaluate results/....json --judge-model gpt-5.x --reasoning-judge
```

输出 `...-metrics-<judge>.json`（逐题分数）与 `...-metrics-<judge>.summary.json`（总分 + 分类），并打印分类汇总。
判官连不上时报错且该题**留空**，不会被悄悄写成 0 分。

## 参考分数

论文（情景记忆设置，LLM-Match）：Human 86.8 / GPT-4V 55.3 / 盲答 GPT-4 33.5。
只有帧数、图像尺寸、prompt、判官都一致才可比。

## 目录

```
openeqa_eval/
  data.py       数据集加载、抽帧（与上游逐位一致）
  images.py     帧解码 / 缩放 / data URL
  prompts.py    prompt 读取
  client.py     OpenAI 兼容客户端、剥离内联思考链
  scoring.py    LLM-Match 解析、0–100 归一、聚合
  run.py        推理 CLI
  evaluate.py   打分 CLI
openeqa_eval/prompts/  gpt4v / chat / mmbench / mmbench-extra / blind-llm
scripts/        download_frames.sh
tests/          python -m unittest discover tests
```

## 说明

- 抽帧用 `np.round(np.linspace(0, n-1, k)).astype(int)`（含其取整怪癖），与论文 baseline 对齐。
- `gpt4v` 是官方 prompt；`chat` 是给指令模型的小改写，分数不能直接跟榜单比。
- 全量跑最贵的是打分（1636 次判官调用），不是推理。
- 只覆盖情景记忆型 EQA；主动探索型需要仿真器，不在范围内。

## License

MIT，见 `LICENSE`。prompt 模板来自 Meta 的 `open-eqa`（MIT），见 `NOTICE.md`。
