# 基线系统逐句预测（ZhuangBench 200 题全量）

本目录保存 5 个基座模型在 ZhuangBench 200 题上的原始输出，供逐句复核与重算分数。
`scripts/build_review_sheet.py` 读取这些文件生成 `eval/review/zhuangbench_164_review.html`。

## 文件与条件

| 文件 | 模型 | 方向 | 条件 | 条数 |
|---|---|---|---|---|
| `deepseek_zh2za.jsonl` | DeepSeek-v4-flash（`deepseek-chat`） | 中→壮 | strict | 200 |
| `deepseek_za2zh.jsonl` | DeepSeek-v4-flash（`deepseek-chat`） | 壮→中 | strict | 200 |
| `mimo_zh2za.jsonl` | MiMo-v2.6-flash | 中→壮 | plain | 200 |
| `mimo_za2zh.jsonl` | MiMo-v2.6-flash | 壮→中 | strict | 200 |
| `qwen38_zh2za.jsonl` | Qwen3.8-flash | 中→壮 | strict | 200 |
| `qwen38_za2zh.jsonl` | Qwen3.8-flash | 壮→中 | strict | 200 |
| `glm_zh2za.jsonl` | GLM-5.3-flash | 中→壮 | plain | 199 |
| `glm_za2zh.jsonl` | GLM-5.3-flash | 壮→中 | plain | 197 |

- **strict**：提示词为“请将下面的 X 翻译成 Y。只输出译文本身，不要任何解释、标题、格式标记或原文对照。”
- **plain**：提示词为“请将下面的 X 翻译成 Y。”，不加输出约束。
- 所有请求 `temperature=0`，统一 system prompt“你是壮汉翻译助手。”。
- MiMo 关闭思考模式；Qwen 关闭 `enable_thinking`；GLM 输出后做截断清洗（去掉“词汇解析”等后缀）。

## 条件不统一的原因

基线是在不同批次跑出来的：DeepSeek、Qwen 与 MiMo 壮→中来自同一批 strict 评测；MiMo 中→壮与 GLM 双向来自早期 plain 批。
为保持“实际跑过什么就公开什么”，这里按原始条件原样发布，并在审阅表里对每条输出做同样的后处理（去标签、取首个译文块），
避免格式差异被误读为翻译质量差异。**主表分数以 `eval/results/zhuangbench_official.json` 为准。**

GLM 少 1–3 条是 API 多次重试后仍返回空或报错，未做补造。

## 字段

```json
{"id": 15, "dir": "zh2za", "model": "DeepSeek-v4-flash", "condition": "strict", "output": "..."}
```

- `id`：ZhuangBench 200 题中的题号（0–199），与 `eval/results/ablation/zb_test_full_200.json` 对应。
- `dir`：`zh2za` 中→壮，`za2zh` 壮→中。
- `output`：模型原始输出（未截断；评分脚本会做统一清洗）。
