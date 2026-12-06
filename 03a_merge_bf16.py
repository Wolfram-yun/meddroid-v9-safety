# 03a_merge_bf16.py
# 合并 LoRA 与 llama.cpp imatrix 导出命令（Colab High-RAM 运行）
# 注意：若 INIT_FROM_V9_LORA=True，合并时必须复现先合并 V9_LORA_ID 再合并新训 final_adapter 的顺序。

import os
import shutil
import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

BASE_MODEL_ID = "google/medgemma-4b-it"
V9_LORA_ID = "CryptoGod97/meddroid-v9-lora"
INIT_FROM_V9_LORA = True  # 必须与训练脚本保持一致！

NEW_ADAPTER_DIR = "./runs/medgemma4b_safety_bf16_lora/final_adapter"
MERGED_DIR = "./exports/medgemma4b_safety_merged_bf16"

base_model = AutoModelForImageTextToText.from_pretrained(
    BASE_MODEL_ID, torch_dtype=torch.bfloat16, device_map="cpu"
)
if INIT_FROM_V9_LORA:
    base_model = PeftModel.from_pretrained(base_model, V9_LORA_ID).merge_and_unload()

merged = PeftModel.from_pretrained(base_model, NEW_ADAPTER_DIR).merge_and_unload()
merged.save_pretrained(MERGED_DIR, safe_serialization=True)

processor = AutoProcessor.from_pretrained(BASE_MODEL_ID)
processor.save_pretrained(MERGED_DIR)

# 补齐原仓 tokenizer.model / generation_config.json (含 eos_token_id: [1, 106]) / chat_template.jinja
cache_dir = snapshot_download(
    BASE_MODEL_ID,
    allow_patterns=[
        "tokenizer.model",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "generation_config.json",
        "chat_template.jinja",
    ],
)
for fname in os.listdir(cache_dir):
    dst = os.path.join(MERGED_DIR, fname)
    if not os.path.exists(dst):
        shutil.copy2(os.path.join(cache_dir, fname), dst)

print("Merged BF16 model ready ->", MERGED_DIR)

# --- 随后在 Colab Shell 中执行 llama.cpp 转换与临床 imatrix 量化（不传 --mmproj，不覆盖 add_bos_token） ---
# 1. 拉取并编译最新 llama.cpp（确保支持 Gemma 3 iSWA 与完整 EOG 映射）
# git clone https://github.com/ggml-org/llama.cpp.git
# cd llama.cpp
# cmake -B build -DGGML_CUDA=ON
# cmake --build build --config Release -j --target llama-imatrix llama-quantize llama-cli llama-perplexity
#
# 2. 转单文件纯文本 BF16 GGUF（不传 --mmproj 自动仅导出语言层）
# python3 convert_hf_to_gguf.py ../exports/medgemma4b_safety_merged_bf16 \
#   --outfile ../exports/medgemma4b_safety_bf16.gguf \
#   --outtype bf16
#
# 3. 用 150 条渲染临床对话生成 imatrix（--parse-special 解析 <start_of_turn>/<end_of_turn>，不加 --process-output）
# ./build/bin/llama-imatrix \
#   -m ../exports/medgemma4b_safety_bf16.gguf \
#   -f ../data_meddroid_v9/clinical_calib_150.txt \
#   -o ../exports/clinical_imatrix.gguf \
#   -ngl 99 \
#   -c 2048 \
#   --parse-special \
#   --output-frequency 10
#
# 4. 量化为最终交付的 Q4_K_M GGUF（约 2.32 GiB）
# ./build/bin/llama-quantize \
#   --imatrix ../exports/clinical_imatrix.gguf \
#   ../exports/medgemma4b_safety_bf16.gguf \
#   ../exports/medgemma4b_safety_Q4_K_M.gguf \
#   Q4_K_M
#
# 5. 验收测试 #1 与 #3（元数据核查 + BF16 vs Q4_K_M 量化 KLD/PPL 掉点测算）
# python3 gguf-py/gguf/scripts/gguf_dump.py --no-tensors ../exports/medgemma4b_safety_Q4_K_M.gguf | grep -E "architecture|sliding_window|bos_token|eos_token|eot_token|imatrix|add_bos"
# 用独立验证文本测 KLD（先准备 val_ppl_50.txt，绝不使用 clinical_calib_150.txt）
# ./build/bin/llama-perplexity -m ../exports/medgemma4b_safety_bf16.gguf -f ../data_meddroid_v9/val_ppl_50.txt --kl-divergence-base-out ../exports/bf16.logits -ngl 99
# ./build/bin/llama-perplexity -m ../exports/medgemma4b_safety_Q4_K_M.gguf -f ../data_meddroid_v9/val_ppl_50.txt --kl-divergence-base ../exports/bf16.logits --kl-divergence -ngl 99
