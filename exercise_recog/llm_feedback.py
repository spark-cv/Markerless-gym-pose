"""
로컬 LLM(Ollama) 피드백 모듈 — 의존성 없이 stdlib HTTP만 사용.

두 가지 용도:
  - classify_llm(): 전통 분류기 신뢰도가 낮을 때 2차 의견(zero-shot 분류)
  - coach(): 운동명 확정 후 자연어 자세 피드백/코칭
Ollama 서버(localhost:11434)가 없으면 graceful 폴백.
"""

import json
import urllib.error
import urllib.request

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen2.5:7b"  # 한국어·추론 품질 위해 7B 사용 (RTX 3060 12GB 적합)

CANDIDATES = """후보 운동과 특징:
- 숄더/체스트 프레스: 팔꿈치·어깨 큰 가동, 손목이 위로 올라감, 다리 정지
- 스쿼트: 무릎·고관절 동시 굴곡, 골반이 수직으로 크게 하강
- 레그 프레스: 무릎·고관절 굴곡, 골반 높이는 거의 고정(앉은 자세)
- 바이셉 컬: 팔꿈치만 굴곡, 어깨 고정, 손목 높이 변화 작음
- 데드리프트: 고관절 주도 굴곡·신전, 골반 높이 변화"""


def _chat(system, user, timeout=120):
    body = json.dumps({
        "model": resolve_model(),
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "stream": False,
        "options": {"temperature": 0.2},
    }).encode()
    req = urllib.request.Request(OLLAMA_URL, data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())["message"]["content"].strip()


def _installed_models():
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=3) as r:
            return [m["name"] for m in json.loads(r.read()).get("models", [])]
    except Exception:
        return []


def available():
    return len(_installed_models()) > 0


def resolve_model():
    """설정 모델이 있으면 그걸, 없으면 설치된 첫 모델."""
    global MODEL
    models = _installed_models()
    if MODEL in models:
        return MODEL
    if models:
        MODEL = models[0]
    return MODEL


def classify_llm(feature_text):
    """신뢰도 낮을 때 LLM 2차 분류. return (운동명문자열, 근거)"""
    sys_p = "너는 헬스 트레이너다. 관절 움직임 데이터로 어떤 운동인지 판정한다. 반드시 한국어로만 답하라(중국어·영어 금지)."
    user_p = f"{CANDIDATES}\n\n[관측 데이터]\n{feature_text}\n\n위 후보 중 어떤 운동인가? '운동명: 근거' 한 줄로 답하라."
    return _chat(sys_p, user_p)


def coach(exercise, reps, feature_text):
    """운동 확정 후 자연어 자세 피드백."""
    sys_p = "너는 헬스 트레이너다. 간결하고 구체적인 자세 피드백을 한국어 2~3문장으로 준다. 반드시 한국어로만 답하라(중국어·영어 금지)."
    user_p = (f"운동: {exercise}, 추정 반복: {reps}회\n[관절 데이터]\n{feature_text}\n\n"
              "좌우 가동범위 차이나 부족한 가동범위가 있으면 지적하고, 없으면 잘하고 있다고 격려하라.")
    return _chat(sys_p, user_p)


if __name__ == "__main__":
    print("Ollama 사용 가능:", available())
    if available():
        print(_chat("너는 간결한 조수다.", "한 단어로 답: 하늘 색깔?"))
