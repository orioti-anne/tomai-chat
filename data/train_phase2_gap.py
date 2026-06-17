"""
tomai Phase 2 학습 — RunPod (QLoRA, CUDA)
베이스: tomai_phase1_merged (KoAlpaca Phase 1 완료)
데이터: gap_train.jsonl (1,805개) + KoAlpaca 리플레이 20%

설계 원칙:
- QLoRA (4-bit NF4): Phase 1 merged를 4-bit로 재로드
- r=64: 도메인 전문 추론을 위한 고용량 어댑터
- LR=5e-5: Phase 1 지식(한국어 대화 포맷) 붕괴 방지 — 보수적 학습률
- max_seq_length=4096: 농업 문서 길이 대응
- KoAlpaca 20% 리플레이: Catastrophic Forgetting 방지
- Response Masking: 어시스턴트 답변 영역만 loss 계산
- 3 epoch: 1.8K 데이터 적정 반복

⚠️ GPU: RTX 4090 (24GB)
   → RunPod 표준 템플릿 사용 가능 (PyTorch 2.x + CUDA 12.x)
   → pip install bitsandbytes transformers peft trl datasets accelerate
"""
import json, random, torch
from dataclasses import dataclass
from typing import Any, Dict, List
from datasets import load_dataset, Dataset
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, PeftModel, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

BASE_MODEL = "./tomai_phase1_merged"
DATA_FILE  = "./gap_train.jsonl"
OUTPUT_DIR = "./tomai_phase2_lora"
MERGED_DIR = "./tomai_phase2_merged"

MAX_SEQ_LEN  = 4096
BATCH_SIZE   = 2
GRAD_ACCUM   = 8     # 유효 배치 = 16
LR           = 5e-5
EPOCHS       = 3
REPLAY_RATIO = 0.20  # KoAlpaca 리플레이 비율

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

# ── GAP 데이터 로드 ──────────────────────────────────────────
print("GAP 데이터 로드 중...")
gap_data = [json.loads(l) for l in open(DATA_FILE)]
print(f"GAP 항목: {len(gap_data)}개")

# ── KoAlpaca 리플레이 (Catastrophic Forgetting 방지) ─────────
n_replay = int(len(gap_data) * REPLAY_RATIO)
print(f"KoAlpaca 리플레이 로드 중... (목표 {n_replay}개)")

ko_ds = load_dataset("beomi/KoAlpaca-v1.1a", split="train")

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
        "<|start_header_id|>assistant<|end_header_id|>\n"
        f"{row['output']}<|eot_id|>"
    )}

replay_pool = [to_llama3(row) for row in ko_ds]
random.shuffle(replay_pool)
replay_data = replay_pool[:n_replay]
print(f"리플레이 항목: {len(replay_data)}개")

# ── 혼합 및 train/eval 분할 ─────────────────────────────────
all_data = gap_data + replay_data
random.shuffle(all_data)
n_eval   = 50
eval_ds  = Dataset.from_list(all_data[:n_eval])
train_ds = Dataset.from_list(all_data[n_eval:])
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

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_config,
    device_map="auto",
)
model = prepare_model_for_kbit_training(model)
model.config.use_cache = False

# ── LoRA 설정 (r=64 — 도메인 전문 추론용 고용량) ────────────
lora_cfg = LoraConfig(
    r=64,
    lora_alpha=128,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora_cfg)
model.print_trainable_parameters()

# gap_train.jsonl과 KoAlpaca 리플레이 모두 \n(단일 개행) 통일
RESPONSE_TEMPLATE = "<|start_header_id|>assistant<|end_header_id|>\n"
collator = DataCollatorForCompletionOnlyLM(
    response_template=RESPONSE_TEMPLATE,
    tokenizer=tok,
)

# steps/epoch ≈ (1805*1.2 - 50) / 16 ≈ 132, 3 epoch ≈ 396 steps
args = SFTConfig(
    output_dir=OUTPUT_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LR,
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    fp16=False,
    bf16=True,
    optim="paged_adamw_8bit",
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=30,
    save_strategy="steps",
    save_steps=30,
    save_total_limit=3,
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
base = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL, torch_dtype=torch.bfloat16, device_map="auto"
)
merged = PeftModel.from_pretrained(base, OUTPUT_DIR)
merged = merged.merge_and_unload()
merged.save_pretrained(MERGED_DIR)
tok.save_pretrained(MERGED_DIR)
print(f"머지 완료: {MERGED_DIR}")
