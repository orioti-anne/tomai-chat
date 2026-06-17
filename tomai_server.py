"""
tomai AI 서버 — tomai_v4_mlx (GAP 농업 전문)
- GET  /health : 모델 상태
- POST /chat   : { message, history[] }

실행: cd /Users/macmini/tomai_chat && python tomai_server.py
"""
import asyncio, logging, concurrent.futures, time, gc, re
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel

_MLX_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx_tomai")
_MODEL_LOCK = asyncio.Lock()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("tomai_server")

MODEL_PATH = "/Users/macmini/tomai_chat/tomai_v4_mlx"

SYSTEM_PROMPT = (
    "너는 토마토 스마트팜 플랫폼 'tomai'의 AI 어드바이저입니다. "
    "농촌진흥청 GAP 표준재배지침서에 명시된 내용만을 근거로 토마토 재배 농민에게 정확한 수치와 방법을 안내합니다. "
    "지침서에 없는 내용은 절대 추측하지 않으며, 모르는 경우 '해당 내용은 지침서에서 확인이 필요합니다'라고 답합니다."
)

IDLE_TIMEOUT = 600

_M: dict = {}
_STATE = {"last_req": 0.0}

# 생성 중단 패턴
_STOP_STRINGS = [
    "<|eot_id|>", "<|end_of_text|>", "<|",
    "추가 설명", "추가설명", "추가 답변", "추가답변",
    "참고 자료", "참고자료", "http", "www.",
    "출처:", "출처 :", "[출처", "(출처",
    "참고문헌", "참고 문헌", "## ", "# ",
    "제1장", "제2장", "제3장",
    "* * *", "정식 개강", "재채기",
    "1단계", "2단계", "3단계",
    "\n",                      # 줄바꿈 = heading+bullet 멀티라인 방지
    "user\n", "assistant\n",
    "(참고:", "참고 :", "[참고",
    "지침서 제", "부칙제",
]

# 명백한 hallucination 마커 — 감지 시 fallback 반환
_HALLUCINATION_MARKERS = [
    "인간과 동물", "동물과 인간",
    "공중위험", "공동주거",
    "법률적", "수술을 집행",
    "대다의 국가", "국가에서는",
    "개강일",
    "환자를 격리", "병원 내", "감별진", "역전환 진료",
    "집행하여야", "집행해야", "집행합니다", "집행하여", "집행하는",
    "법 제", "관리법 제", "표지재량",
    "토경(測地)", "측지",
    ":warning:", ":error:",
    # 사람 의학 용어
    "치과", "입원", "역전염", "자가관리 프로그램",
    "체온을 조절", "열이 방치", "병원을 나와",
    "자격증 발급",
    # 비농업 행정/규정 언어
    "비례 분할 배분", "극도로 높여야",
    "의무적으로 시행", "해야만 이와 동시에",
    "주) 로 정기적", "총 약 한 달 동안 비료",
    # 공문서/법령 스타일 hallucination
    "공고일", "공인상식", "부로 시행", "약品",
    "처방하는 약", "약품 추천", "공모 공모",
    "제1회", "제2회", "제3회",
    "안전성 및 효능", "상호명과 공인",
    # 온도/기후 맥락에서의 화재/사고 언어
    "화재가 발생한 경우", "임계온도에 도달하여",
    "대다수의 GAP 농민들의 경험",
    # 가짜 기술/공학 언어 — 농업 어드바이저에 부적절
    "구현 완료", "판정 결과물", "수치 데이터",
    "방향 성장률", "세포가 대량 분해",
    "반드시 감지해야", "극대화하여 과실",
    # 농업 문맥에서 이상한 표현
    "비정하게 작용", "비정신으로", "기형성상",
    "가볍게 떨어지는 것을 관찰", "집중 발생률이 높아질 때 제한",
    # 화재/연소 — 작물 재배에 적용 불가
    "연소 처리", "불기하여", "소각하여", "연소하여",
    "흑연이나", "태워서 소멸",
    # 논문/보고서 문체
    "본 연구에서", "실험 결과", "시험 결과에 따르면",
    "데이터 분석", "통계적으로", "유의미한 차이",
    # 제조업/식품가공 언어 — 농업 어드바이저에 부적절
    "원물 제조", "공정 단계를", "원물 제조 가동",
    "조제 공정",
    # 규정문서/작동명령 패턴
    "제3화",
    # 행정/제도 언어 — 농업 조언에 부적절
    "공급 제도", "제도가 도입",
    # 행정처분/금지 명령 언어
    "처분 조치", "무단 사용", "금지 처분",
    # 식품가공/제조 언어
    "가공 처리", "가공처리",
    # 건설/제조/작동 명령 언어
    "기동해야", "을 집행", "시공 작업",
    "공정을 거쳐야", "공정을 필히",
    # 법/행정 기관 참조/검사 언어
    "사법적", "국립과학연구원",
    "검출되어야", "공식 인증 승인", "소비자 단체",
    # 법령 준수/의거 언어 — 농업 어드바이저에 부적절
    "에 의거", "준수하여야", "준수해야만",
    "농작업 등에 관한", "관리법에 의거",
    # 사람에게만 쓰는 표현 — 식물/장비에 적용 시 환각
    "격려하셔야",
    "진료를 받", "진료 받",
]

# 농업 도메인 키워드 — 최소 1개 이상 있어야 유효한 답변
_DOMAIN_KEYWORDS = [
    "온도", "습도", "환기", "관수", "급액", "양액", "EC", "pH",
    "비료", "시비", "질소", "인산", "칼리", "칼슘",
    "수확", "착색", "정식", "육묘", "파종", "접목",
    "역병", "흰가루", "잿빛", "바이러스", "해충", "응애", "진딧물",
    "방제", "농약", "살포", "화방", "수정", "착과",
    "코코피트", "암면", "배지", "토양", "배액", "드레인",
    "GAP", "CO2", "탄산가스", "광합성", "일사량",
    "전정", "유인", "적심", "곁순", "하엽",
    # 병해 증상/진단 관련
    "과실", "과육", "환부", "병반", "증상", "피해", "감염",
    "병균", "병해", "갈변", "잎마름", "썩음", "낙과", "기형",
    "포자", "균핵", "살균제", "탄저", "세균점무늬",
    # 생육/관리 관련
    "착지", "토경", "수분", "교배", "밀도", "생육",
    "일수", "화방수", "줄기", "잎", "뿌리", "열매",
    # 기본 재배 용어
    "재배", "작물", "온실", "하우스", "농가",
    "가온", "차광", "재식", "원예", "시설재배",
    "병원성", "병원균", "발생", "방어", "예방",
    # 영양/시비 세부
    "마그네슘", "황산", "석회", "퇴비", "유기물",
    "양분", "영양분", "붕소", "철분", "아연", "미량원소",
    "농도", "전기전도도", "ppm", "완충", "산도",
    # 관수/급액 세부
    "급수", "점적", "분사", "배수", "관개",
    # 생육단계
    "작기", "개화기", "영양생장", "생식생장", "발아",
    "초세", "고온장해", "저온장해", "일소", "열과", "공동과",
    # 과실품질
    "당도", "배꼽썩음", "과방", "과중", "과형",
    # 병/균 세부
    "균사", "잿빛곰팡이", "약해", "생리장해",
    # 작업 행위
    "적과", "순지르기", "측지", "절단", "제거",
    # 재배 환경
    "차광률", "광도", "광량", "엽면적", "엽록소",
    # 시비/pH 교정 자재
    "소석회", "고토석회", "생석회", "탄산칼슘", "탄산석회",
    "요소", "복합비료", "수용성비료", "관비", "추비",
    "기저시비", "엽면살포", "부식산", "키토산",
    # 수분/수정 관련
    "토마토톤", "진동수분", "수정벌", "벌통",
    # 병해충 방제 자재
    "살충제", "유황", "메탈락실", "생물농약",
    # 기타 재배 관련
    "생장점", "뇨소", "과경", "수용액",
    "비가림", "터널재배", "지주", "끈",
]


def _load_model():
    if _M:
        return
    logger.info("[load] 모델 로딩: %s", MODEL_PATH)
    from mlx_lm import load
    model, tokenizer = load(MODEL_PATH)
    _M["model"] = model
    _M["tokenizer"] = tokenizer
    logger.info("[load] 모델 로딩 완료")


def _unload_model():
    _M.clear()
    gc.collect()
    try:
        import mlx.core as mx
        mx.clear_cache()
    except Exception:
        pass
    logger.info("[idle] 언로드 완료 — RAM 해제")


async def _ensure_model_loaded():
    if "model" in _M:
        return
    async with _MODEL_LOCK:
        if "model" in _M:
            return
        logger.info("[load] 요청에 의한 모델 재로드 시작...")
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(_MLX_POOL, _load_model)


async def _idle_watcher():
    while True:
        await asyncio.sleep(60)
        if "model" not in _M or _STATE["last_req"] == 0.0:
            continue
        idle = time.time() - _STATE["last_req"]
        if idle > IDLE_TIMEOUT:
            async with _MODEL_LOCK:
                if "model" in _M:
                    logger.info("[idle] %.0f초 비활성 → 모델 언로드", idle)
                    loop = asyncio.get_running_loop()
                    await loop.run_in_executor(_MLX_POOL, _unload_model)


def _cut_at_stop(text: str) -> str:
    cut = len(text)
    for s in _STOP_STRINGS:
        idx = text.find(s)
        if idx != -1 and idx < cut:
            cut = idx
    return text[:cut].strip()


# 한국어 문장 종결 판정 — 경어체 어미만 허용 (비교 "보다"의 오인식 방지)
# "니다"로 일반화: 합니다/됩니다/집니다/있습니다 등 모든 ㅂ니다 종결 포함
_SENT_TERMINAL = re.compile(
    r'니다[.。]?\s*$'
    r'|[.!?。]\s*$'
    r'|요[.。]?\s*$'
)
_SENT_BOUNDARY = re.compile(
    r'니다[.。]?(?=\s)'
    r'|[.!?。](?=\s)'
    r'|요[.。]?(?=\s)'
)


def _trim_to_last_complete_sentence(text: str) -> str:
    """불완전 문장 말미 제거 — 경어체 어미/구두점 기준으로 마지막 완성 문장 반환"""
    t = text.strip()
    if not t:
        return ""
    # 이미 완전한 종결어미/구두점으로 끝남
    if _SENT_TERMINAL.search(t):
        return t
    # 내부에서 마지막 완전한 문장 경계 탐색
    matches = list(_SENT_BOUNDARY.finditer(t))
    if matches:
        end = matches[-1].end()
        trimmed = t[:end].strip()
        if len(trimmed) >= 10:
            return trimmed
    return ""  # 완전한 문장 없음 → 길이 체크에서 필터링


def _dedup_sentences(text: str) -> str:
    sentences = re.split(r'(?<=[다요]\.)\s+|(?<=[.!?。])\s+', text.strip())
    seen = []
    result = []
    for s in sentences:
        s = s.strip()
        if not s:
            continue
        if len(s) >= 20 and s in seen:
            break
        seen.append(s)
        result.append(s)
    return ' '.join(result)


def _trim_to_sentences(text: str, max_sents: int = 1) -> str:
    """최대 N문장으로 제한 — 경어체 어미 기준"""
    matches = list(_SENT_BOUNDARY.finditer(text))
    if not matches:
        # 전체 텍스트가 하나의 완성 문장인 경우
        if _SENT_TERMINAL.search(text):
            return text.strip()
        return text
    if len(matches) >= max_sents:
        return text[:matches[max_sents - 1].end()].strip()
    return text


_FOREIGN_SCRIPT = re.compile(
    r'[؀-ۿ֐-׿฀-๿Ѐ-ӿ'   # 아랍어, 히브리어, 태국어, 키릴
    r'぀-ゟ゠-ヿ'           # 일본어 히라가나/가타카나
    r'一-鿿'               # CJK 한자
    r'Ͱ-Ͽ'      # 그리스 문자 (α, β, ν 등 혼용 환각)
    r']'
)


def _has_harmful_content(text: str) -> bool:
    """항상 적용: 마커/외국어스크립트/공문서 패턴 감지"""
    if any(m in text for m in _HALLUCINATION_MARKERS):
        return True
    if _FOREIGN_SCRIPT.search(text):
        return True
    if re.search(r'\*\*[^*]+\*\*', text) and re.search(r'공고|공모|시행|처방|효능|안전성', text):
        return True
    if re.search(r'\b\d{4}\.\d{2}\.\d{2}\b', text):
        return True
    return False


def _lacks_domain_keywords(text: str) -> bool:
    """도메인 질문 전용: 도메인 키워드 없으면 True"""
    text_compact = re.sub(r'\s', '', text)
    return not any(re.sub(r'\s', '', k) in text_compact for k in _DOMAIN_KEYWORDS)


_HAN_FIXES = {
    "예防": "예방", "防": "방", "藥": "약", "菌": "균", "病": "병",
    "溫": "온", "度": "도", "水": "수", "土": "토", "葉": "엽",
}


def _clean_formatting(text: str) -> str:
    """마크다운 볼드/bullet 제거 및 한자 교정"""
    # "* **heading**: content" → "content"
    text = re.sub(r'^\s*\*\s+\*\*[^*]+\*\*\s*:\s*', '', text.strip())
    # 줄 앞 bullet 제거
    text = re.sub(r'^\s*[*\-]\s+', '', text)
    # 마크다운 볼드 제거
    text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)
    # 한자 교정
    for k, v in _HAN_FIXES.items():
        text = text.replace(k, v)
    return text.strip()


def _clean_bullets(text: str) -> str:
    """bullet 항목 2개 초과 시 잘라냄 (포맷 정리 후 호출됨)"""
    lines = text.split('\n')
    result = []
    bullet_count = 0
    for line in lines:
        if re.match(r'^\s*\*\s', line) or re.match(r'^\s*-\s', line):
            bullet_count += 1
            if bullet_count > 2:
                break
        result.append(line)
    return '\n'.join(result).strip()


_FALLBACK = "해당 내용은 지침서에서 확인이 필요합니다."
_TOMATO_KEYWORDS = ["토마토", "방울토마토", "대추토마토", "스마트팜"]


def _generate(message: str, history: list) -> str:
    from mlx_lm import stream_generate
    from mlx_lm.sample_utils import make_sampler, make_logits_processors

    tokenizer = _M["tokenizer"]

    # 도메인 질문 여부 (농업 키워드 포함 여부)
    is_domain_q = any(k in message for k in _DOMAIN_KEYWORDS)

    # 학습 데이터와 동일한 포맷: 헤더 뒤 단일 \n
    BOS = "<|begin_of_text|>"
    def _turn(role, content):
        return f"<|start_header_id|>{role}<|end_header_id|>\n{content}<|eot_id|>"

    # 도메인 질문이면서 토마토 언급이 없을 때만 컨텍스트 추가
    if is_domain_q and not any(k in message for k in _TOMATO_KEYWORDS):
        contexted = f"토마토 재배에서 {message}"
    else:
        contexted = message

    # 학습 데이터가 질문 형식이므로 물음표 없으면 자동 추가
    if not contexted.rstrip().endswith(("?", ".", "!")):
        contexted = contexted.rstrip() + "?"

    prompt = BOS + _turn("system", SYSTEM_PROMPT)
    for turn in history[-4:]:
        prompt += _turn("user", turn.get("user", ""))
        prompt += _turn("assistant", turn.get("assistant", ""))
    prompt += _turn("user", contexted)
    prompt += "<|start_header_id|>assistant<|end_header_id|>\n"

    accumulated = ""
    for resp in stream_generate(
        _M["model"], tokenizer,
        prompt=prompt,
        max_tokens=220,           # 2문장 허용을 위해 증가
        sampler=make_sampler(temp=0.05),
        logits_processors=make_logits_processors(
            repetition_penalty=1.4,
            repetition_context_size=64,
        ),
    ):
        accumulated += resp.text

        stop_found = False
        for s in _STOP_STRINGS:
            if s in accumulated:
                accumulated = accumulated[:accumulated.find(s)]
                stop_found = True
                break

        if stop_found or resp.finish_reason == "stop":
            break

    text = accumulated.strip()

    text = _clean_formatting(text)
    text = _clean_bullets(text)
    text = _trim_to_last_complete_sentence(text)
    text = _dedup_sentences(text)
    text = _trim_to_sentences(text, max_sents=3)

    # ── 공통 필터 (도메인 여부 무관) ──────────────────────────────
    if _has_harmful_content(text) or len(text) < 10:
        logger.info("[filter] harmful/short → fallback | text=%r", text[:60])
        return _FALLBACK

    # ── 도메인 질문 전용 필터 ──────────────────────────────────────
    if is_domain_q:
        # 답변에 도메인 키워드 없으면 주제 이탈
        if _lacks_domain_keywords(text):
            logger.info("[filter] no domain kw → fallback | text=%r", text[:60])
            return _FALLBACK

        # 핵심 키워드 질문-답변 일관성
        for kw in ("EC", "pH", "CO2", "중금속"):
            if kw in message and kw not in text:
                logger.info("[filter] kw '%s' missing from reply → fallback", kw)
                return _FALLBACK

        # 첫 문장에 도메인 키워드 없으면 fallback (짧은 도입부 예외 허용)
        first_sent = re.split(r'[다요][.。]?\s|[.!?]\s', text)[0]
        first_compact = re.sub(r'\s', '', first_sent)
        if not any(re.sub(r'\s', '', k) in first_compact for k in _DOMAIN_KEYWORDS):
            text_compact = re.sub(r'\s', '', text)
            if len(first_sent) > 40 or not any(re.sub(r'\s', '', k) in text_compact for k in _DOMAIN_KEYWORDS):
                logger.info("[filter] no domain kw in first_sent → fallback | first=%r", first_sent[:60])
                return _FALLBACK

    return text


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("[startup] 서버 시작 — 첫 요청 시 모델 로드")
    watcher = asyncio.create_task(_idle_watcher())
    yield
    watcher.cancel()


app = FastAPI(title="tomai AI Server", lifespan=lifespan)


class ChatRequest(BaseModel):
    message: str
    history: list = []


class ChatResponse(BaseModel):
    reply: str


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    msg = req.message.strip()
    if not msg:
        return ChatResponse(reply="")
    logger.info("[chat] %r", msg[:80])
    await _ensure_model_loaded()
    _STATE["last_req"] = time.time()
    loop = asyncio.get_running_loop()
    reply = await loop.run_in_executor(_MLX_POOL, _generate, msg, req.history)
    return ChatResponse(reply=reply)


@app.get("/health")
async def health():
    idle_sec = int(time.time() - _STATE["last_req"]) if _STATE["last_req"] else 0
    return {"status": "ok", "model": "tomai_v4_mlx", "loaded": bool(_M), "idle_sec": idle_sec}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("tomai_server:app", host="0.0.0.0", port=8003, reload=False)
