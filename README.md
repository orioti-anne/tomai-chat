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

## 서비스 연동

별도의 공개 엔드포인트는 없으며, 내부 전용(localhost) 서버입니다.
[tomAI 웹서버](https://github.com/orioti-anne/tomai)가 [tomai.orioti.com/chat](https://tomai.orioti.com/chat)에서
이 서버로 내부 프록시 요청을 전달하는 구조입니다.
