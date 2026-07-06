# 하이브리드 운동 인식 (전통 분류기 + 로컬 LLM)

3D 스켈레톤 시리얼에서 **어떤 운동인지 분류 + 자세 피드백**을 생성한다.

## 구조 (하이브리드)

```
스켈레톤 3D 시리얼 (RTMPose 삼각측량, COCO17)
 → features.py  : 관절각 시계열 + 가동범위 + 반복 카운트
 → classify.py  : 규칙 기반 분류 (운동명 + 신뢰도)  ← 빠름·결정적·실시간
 → [신뢰도 게이팅]
      높음 → 전통 결과 채택, LLM은 코칭만
      낮음 → llm_feedback.py 로 LLM 2차 분류 폴백
 → llm_feedback.py : 로컬 LLM(Ollama) 자연어 자세 피드백
```

- **전통 분류기**: 실시간 핵심 경로. 관절 가동범위·골반/손목 높이 변화로 운동 시그니처 매칭.
- **LLM (Ollama qwen2.5:7b)**: 애매한 케이스 2차 의견 + 자연어 코칭. 가끔만 호출되어 실시간 부담 없음.

## 실행

```bash
# Ollama 서버 (한 번)
ollama serve &

# end-to-end
python run.py rtmpose_dense --conf_thr 0.6
```

각 모듈은 단독 실행도 가능: `python features.py <run>`, `python classify.py <run>`.

## 현재 한계 (정직하게)

- 검증 데이터가 **단일 인물·단일 운동**(헬스 기구) + 삼각측량 노이즈 + 10초 혼합 윈도우라,
  전통 분류기 신뢰도가 낮게 나옴 → 이 경우 LLM 폴백이 동작(설계 의도대로).
- **정확한 분류엔**: ① 운동별 라벨 데이터로 분류기 튜닝, ② 깨끗한 반복 구간 윈도잉,
  ③ (선택) ST-GCN 등 학습 기반 분류기로 교체가 필요.
- LLM은 라벨이 없을 때 zero-shot 분류 + 코칭으로 가치를 냄.

## 파일

| 파일 | 역할 |
|---|---|
| `features.py` | 스켈레톤 → 관절각·반복·텍스트 요약 |
| `classify.py` | 규칙 기반 운동 분류 + 신뢰도 |
| `llm_feedback.py` | Ollama 호출 (2차 분류 + 코칭), 의존성 없는 stdlib HTTP |
| `run.py` | 하이브리드 end-to-end |
