# tomAI LLM Chat Server

토마토 재배 상담 LLM 추론 서버 (FastAPI + MLX)

## 모델 구성

- Base: Llama-3.2-3B
- 1차 파인튜닝: KoAlpaca (한국어 SFT)
- 2차 파인튜닝: GAP 농업 지침 도메인 특화 QLoRA
- 서빙: MLX 4-bit 양자화 변환 (Apple Silicon 추론 최적화)

## 모델 파일

`tomai_v4_mlx/` 디렉터리의 모델 가중치(`*.safetensors`, `tokenizer.json`)는 용량 문제로
저장소에 포함되지 않습니다. 아래 절차로 재생성하세요.

```bash
pip install mlx-lm

mlx_lm.convert \
  --hf-path <fine-tuned 모델 경로 또는 HF repo> \
  --mlx-path tomai_v4_mlx \
  -q
```

## 실행

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt   # 또는 tomai_server.py 상단 의존성 참고

python tomai_server.py
```

서버는 기본적으로 `:8003` 포트에서 `/chat` 엔드포인트를 제공합니다.
