"""
tomai Phase 1 학습 — RunPod (QLoRA, CUDA)
베이스: meta-llama/Llama-3.2-3B
데이터: beomi/KoAlpaca-v1.1a (52,000개 한국어 인스트럭션)

설계 원칙:
- QLoRA (4-bit NF4): VRAM 절감, 3B 모델 기준 ~2GB
- r=16: 범용 대화 형식·지시어 응답 능력 학습에 적합한 어댑터 크기
- LR=2e-4: Phase 1 신규 학습, 빠르고 과감한 학습률
- Response Masking: 어시스턴트 답변 영역만 loss 계산
- 2 epoch: 52K 데이터 기준 충분, 과적합 방지

⚠️ GPU: RTX 4090 (24GB)
   → RunPod 표준 템플릿 사용 가능 (PyTorch 2.x + CUDA 12.x)
   → pip install bitsandbytes transformers peft trl datasets accelerate
"""
import random, torch
from dataclasses import dataclass
from typing import Any, Dict, List
from datasets import load_dataset, Dataset
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, PeftModel, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

BASE_MODEL = "meta-llama/Llama-3.2-3B"
OUTPUT_DIR = "./tomai_phase1_lora"
MERGED_DIR = "./tomai_phase1_merged"

MAX_SEQ_LEN = 1024   # KoAlpaca 대부분 짧음
BATCH_SIZE   = 4
GRAD_ACCUM   = 4     # 유효 배치 = 16
LR           = 2e-4
EPOCHS       = 2

random.seed(42)

# ── Response Masking 콜레이터 (trl 1.x 대응 인라인 구현) ─────
@dataclass
class DataCollatorForCompletionOnlyLM:
    response_template: str
    tokenizer: Any
    ignore_index: int = -100

    def __post_init__(self):
        self.response_token_ids = self.tokenizer.encode(
            self.response_template, add_special_tokens=False
        )

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        input_ids = [torch.tensor(f["input_ids"]) for f in features]
        padded = torch.nn.utils.rnn.pad_sequence(
            input_ids, batch_first=True,
            padding_value=self.tokenizer.pad_token_id
        )
        labels = padded.clone()
        resp = self.response_token_ids
        resp_len = len(resp)

        for i, ids in enumerate([f["input_ids"] for f in features]):
            found = False
            for j in range(len(ids) - resp_len, -1, -1):
                if list(ids[j:j + resp_len]) == resp:
                    labels[i, :j + resp_len] = self.ignore_index
                    found = True
                    break
            if not found:
                labels[i] = self.ignore_index

        labels[padded == self.tokenizer.pad_token_id] = self.ignore_index
        return {
            "input_ids": padded,
            "attention_mask": padded.ne(self.tokenizer.pad_token_id),
            "labels": labels,
        }

# ── KoAlpaca 로드 및 LLaMA3 포맷 변환 ──────────────────────
print("KoAlpaca 로드 중...")
ds = load_dataset("beomi/KoAlpaca-v1.1a", split="train")
print(f"총 {len(ds)}개")

RESPONSE_TEMPLATE = "<|start_header_id|>assistant<|end_header_id|>\n\n"

def to_llama3(row):
    user = row["instruction"]
    if row.get("input", "").strip():
        user += "\n" + row["input"]
    return {"text": (
        "<|begin_of_text|>"
        "<|start_header_id|>system<|end_header_id|>\n\n"
        "당신은 유능한 AI 어시스턴트입니다. 질문에 친절하고 정확하게 답변하세요.<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\n"
        f"{user}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
        f"{row['output']}<|eot_id|>"
    )}

data = [to_llama3(row) for row in ds]
random.shuffle(data)

n_eval   = max(500, int(len(data) * 0.01))
eval_ds  = Dataset.from_list(data[:n_eval])
train_ds = Dataset.from_list(data[n_eval:])
print(f"train: {len(train_ds)} / eval: {len(eval_ds)}")

# ── QLoRA 4-bit 설정 ─────────────────────────────────────────
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

# ── 토크나이저 & 모델 ────────────────────────────────────────
tok = AutoTokenizer.from_pretrained(BASE_MODEL)
tok.pad_token = tok.eos_token
tok.padding_side = "right"
if not tok.chat_template:
    tok.chat_template = (
        "{% for message in messages %}"
        "{% if message['role'] == 'system' %}"
        "<|start_header_id|>system<|end_header_id|>\n\n{{ message['content'] }}<|eot_id|>"
        "{% elif message['role'] == 'user' %}"
        "<|start_header_id|>user<|end_header_id|>\n\n{{ message['content'] }}<|eot_id|>"
        "{% elif message['role'] == 'assistant' %}"
        "<|start_header_id|>assistant<|end_header_id|>\n\n{{ message['content'] }}<|eot_id|>"
        "{% endif %}{% endfor %}"
        "{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>\n\n{% endif %}"
    )

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_config,
    device_map="auto",
)
model = prepare_model_for_kbit_training(model)
model.config.use_cache = False

# ── LoRA 설정 (r=16 — 범용 대화 능력) ───────────────────────
lora_cfg = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_cfg)
model.print_trainable_parameters()

collator = DataCollatorForCompletionOnlyLM(
    response_template=RESPONSE_TEMPLATE,
    tokenizer=tok,
)

# steps/epoch ≈ 51500 / 16 ≈ 3219, 2 epoch ≈ 6438 steps
args = SFTConfig(
    output_dir=OUTPUT_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LR,
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    fp16=False,
    bf16=True,
    optim="paged_adamw_8bit",
    logging_steps=100,
    eval_strategy="steps",
    eval_steps=1000,
    save_strategy="steps",
    save_steps=1000,
    save_total_limit=2,
    load_best_model_at_end=True,
    report_to="none",
    max_length=MAX_SEQ_LEN,
    dataset_text_field="text",
)

trainer = SFTTrainer(
    model=model,
    processing_class=tok,
    args=args,
    train_dataset=train_ds,
    eval_dataset=eval_ds,
    data_collator=collator,
)

trainer.train()
trainer.save_model(OUTPUT_DIR)
print(f"LoRA 저장 완료: {OUTPUT_DIR}")

# ── 머지: 4-bit → bf16 풀 모델 ──────────────────────────────
print("머지 중 (bf16 풀 모델로 변환)...")
base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.bfloat16, device_map="auto")
merged = PeftModel.from_pretrained(base, OUTPUT_DIR)
merged = merged.merge_and_unload()
merged.save_pretrained(MERGED_DIR)
tok.save_pretrained(MERGED_DIR)   # chat_template 포함 저장
print(f"머지 완료: {MERGED_DIR}")
