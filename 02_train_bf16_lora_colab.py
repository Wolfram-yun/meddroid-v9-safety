# 02_train_bf16_lora_colab.py
# Colab L4/A100 纯 bf16 LoRA 训练 + Masking & 单 <bos> 自检
# 按 "# %%" 分格贴进 Colab Notebook 即可运行。
# 核心防呆：锁定依赖版本、确认 bf16、冻结视觉塔与投影层、
# 用 prompt/completion 双列绕开 medgemma-4b-it 缺失 {% generation %} 标签的静默 bug，
# 且开训前强制打印解码边界。

# %% [Cell 1] 环境安装与硬件/版本硬断言（先在 Colab 勾选 L4/A100 + High-RAM）
# !pip install -q --upgrade "transformers>=4.52.4,<5.0.0" "trl>=0.19.0" "peft>=0.15.0" "datasets" "accelerate" "bitsandbytes" "huggingface_hub"

import os
import torch
import transformers
import trl
import peft

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

print("GPU:", torch.cuda.get_device_name(0))
print("VRAM (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))
print("bf16 supported:", torch.cuda.is_bf16_supported())
print(f"transformers={transformers.__version__} | trl={trl.__version__} | peft={peft.__version__}")
assert torch.cuda.is_bf16_supported(), "当前 GPU 不支持原生 bf16（请切换至 Colab L4 或 A100）！"

# %% [Cell 2] 配置区与登录 Hugging Face
from huggingface_hub import login

# login(token="hf_xxx")  # 门控仓库 google/medgemma-4b-it 需提前在 HF 同意协议并登录

BASE_MODEL_ID = "google/medgemma-4b-it"
V9_LORA_ID = "CryptoGod97/meddroid-v9-lora"
INIT_FROM_V9_LORA = True  # True: 先在 bf16 合并 V9 r=8 adapter 作热启动再挂新 r=16 LoRA；False: 从原生 medgemma-4b-it 冷启动

TRAIN_JSONL = "./data_meddroid_v9/sft_train_prompt_completion.jsonl"
OUTPUT_DIR = "./runs/medgemma4b_safety_bf16_lora"
DRIVE_BACKUP_DIR = "/content/drive/MyDrive/meddroid_v9_backups"  # 可选：挂载 Drive 后在训练结束打包拷贝

MAX_LENGTH = 3072  # 先检查实际 p95/p99；L4 22.5GB 建议 <=3072，A100 40GB 可设 4096
LORA_R = 16
LORA_ALPHA = 32
LEARNING_RATE = 5e-5  # alpha=2r 下的保守学习率，避免第 1 轮格式过拟合
EPOCHS = 2.0
GRAD_ACCUM = 16  # 有效 batch size = 1 * 16 = 16

# %% [Cell 3] 加载模型（纯 bf16）+ 冻结视觉塔 + 正则挂载语言层 7 线性模块
from transformers import AutoModelForImageTextToText, AutoProcessor
from peft import LoraConfig, PeftModel, get_peft_model

model = AutoModelForImageTextToText.from_pretrained(
    BASE_MODEL_ID,
    torch_dtype=torch.bfloat16,
    attn_implementation="sdpa",  # 严禁 flash_attention_2；L4 长序列优先 sdpa
    device_map="auto",
)

if INIT_FROM_V9_LORA:
    print(f"Warm-starting by merging {V9_LORA_ID} in bf16...")
    model = PeftModel.from_pretrained(model, V9_LORA_ID).merge_and_unload()

model.config.use_cache = False

processor = AutoProcessor.from_pretrained(BASE_MODEL_ID)
tokenizer = processor.tokenizer
tokenizer.padding_side = "right"
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# 显式冻结视觉编码器与多模态投影层
for name, param in model.named_parameters():
    if "vision_tower" in name or "multi_modal_projector" in name:
        param.requires_grad = False

peft_config = LoraConfig(
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$",
    exclude_modules=r".*(vision_tower|multi_modal_projector).*",
)

model = get_peft_model(model, peft_config)
trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
assert trainable_names, "未检测到任何可训练参数！"
assert not any(("vision_tower" in n or "multi_modal_projector" in n) for n in trainable_names), \
    "致命错误：视觉塔或多模态投影层被误挂 LoRA！"
model.print_trainable_parameters()

# %% [Cell 4] 加载数据并检查 token 长度分布（防止 completion 被 max_length 裁掉导致 loss=0）
import numpy as np
from datasets import load_dataset

raw_ds = load_dataset("json", data_files=TRAIN_JSONL, split="train")
# 只保留 TRL prompt/completion 两列，避免冗余元数据干扰 collator
train_ds = raw_ds.select_columns(["prompt", "completion"])

lengths = []
kept_indices = []
for i, ex in enumerate(train_ds):
    full_msgs = ex["prompt"] + ex["completion"]
    ids = tokenizer.apply_chat_template(full_msgs, tokenize=True, add_generation_prompt=False)
    lengths.append(len(ids))
    if len(ids) <= MAX_LENGTH:
        kept_indices.append(i)

print(
    f"Token 长度分位: p50={int(np.percentile(lengths, 50))}, "
    f"p95={int(np.percentile(lengths, 95))}, p99={int(np.percentile(lengths, 99))}, max={max(lengths)}"
)
print(f"保留长度 <= {MAX_LENGTH} 的样本: {len(kept_indices)} / {len(train_ds)}")
train_ds = train_ds.select(kept_indices)

# %% [Cell 5] 构建 SFTTrainer + 开训前强制 Masking 与单 <bos> 自检
from trl import SFTConfig, SFTTrainer

vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
optim_name = "adamw_torch_fused" if vram_gb >= 35 else "adamw_8bit"

sft_args = SFTConfig(
    output_dir=OUTPUT_DIR,
    max_length=MAX_LENGTH,
    completion_only_loss=True,    # prompt/completion 双列下精确屏蔽 prompt，不依赖 {% generation %}
    assistant_only_loss=False,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=GRAD_ACCUM,
    num_train_epochs=EPOCHS,
    learning_rate=LEARNING_RATE,
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    weight_decay=0.01,
    max_grad_norm=0.3,
    bf16=True,
    fp16=False,
    gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False},
    optim=optim_name,
    logging_steps=10,
    save_strategy="steps",
    save_steps=100,               # 约每 0.35–0.4 epoch 存一个 checkpoint 供 500 例 val 选优
    save_total_limit=6,
    seed=42,
    report_to="none",
)

trainer = SFTTrainer(
    model=model,
    processing_class=tokenizer,   # 传入纯文本 tokenizer，绕开 VLM collator 守卫
    train_dataset=train_ds,
    args=sft_args,
)

# --- 强制自检首 Batch（未通过直接中断，绝不盲训） ---
batch = next(iter(trainer.get_train_dataloader()))
input_ids = batch["input_ids"][0].tolist()
labels = batch["labels"][0].tolist()

bos_id = tokenizer.bos_token_id
sot_id = tokenizer.convert_tokens_to_ids("<start_of_turn>")
eot_id = tokenizer.convert_tokens_to_ids("<end_of_turn>")

assert input_ids[0] == bos_id and input_ids[1] == sot_id, (
    f"致命错误：序列开头非单 <bos> + <start_of_turn>！实测前 4 token: {input_ids[:4]} "
    f"(期望 [{bos_id}, {sot_id}])"
)

masked_ids = [tid for tid, lbl in zip(input_ids, labels) if lbl == -100]
unmasked_ids = [tid for tid, lbl in zip(input_ids, labels) if lbl != -100]
assert len(masked_ids) > 0 and len(unmasked_ids) > 0, "致命错误：Masking 异常（全掩码或未掩码）！"

masked_tail = tokenizer.decode(masked_ids[-30:], skip_special_tokens=False)
unmasked_head = tokenizer.decode(unmasked_ids[:40], skip_special_tokens=False)
unmasked_tail = tokenizer.decode(unmasked_ids[-20:], skip_special_tokens=False)

print("=== MASKING 自检通过 ===")
print(f"Total={len(input_ids)} | Masked={len(masked_ids)} | LossTokens={len(unmasked_ids)}")
print("Masked 尾部:", repr(masked_tail))
print("Unmasked 头部:", repr(unmasked_head))
print("Unmasked 尾部:", repr(unmasked_tail))
assert "<start_of_turn>model" in masked_tail, "警告：提示词尾部未对齐 <start_of_turn>model！"
assert unmasked_head.lstrip().startswith("{"), "警告：loss 起始位置不是 JSON 左大括号 '{'！"
assert "<end_of_turn>" in unmasked_tail, "警告：loss 尾部缺少 <end_of_turn>，导出后可能停不下来！"

# %% [Cell 6] 执行训练 + 保存最终 Adapter + 打包备份
trainer.train()

final_adapter_dir = os.path.join(OUTPUT_DIR, "final_adapter")
trainer.model.save_pretrained(final_adapter_dir)
tokenizer.save_pretrained(final_adapter_dir)
print("Saved final adapter ->", final_adapter_dir)

# 若已挂载 Google Drive，训练完单次打包拷贝（避免训练中途直接高频写 Drive）
if os.path.exists("/content/drive/MyDrive"):
    import shutil
    os.makedirs(DRIVE_BACKUP_DIR, exist_ok=True)
    archive_path = shutil.make_archive("./medgemma4b_safety_adapter", "zip", final_adapter_dir)
    shutil.copy2(archive_path, DRIVE_BACKUP_DIR)
    print("Backed up zip to Drive:", DRIVE_BACKUP_DIR)

# 训练完成后如需防止半夜空烧 Compute Units，取消下行注释：
# from google.colab import runtime; runtime.unassign()
