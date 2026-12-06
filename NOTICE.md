# 이용 조건과 출처

## 1. 프로그램 코드
MIT 라이선스입니다(`LICENSE`). 저작권 표시를 남기면 누구나 고쳐 쓰고 다시 배포할 수 있습니다.

## 2. 학습된 모델 파일 (비영리 연구·교육용)
아래 파일은 이용 조건이 있는 자료로 학습해 만들었습니다. **비영리 연구·교육 목적으로만** 쓸 수 있고, 쓸 때는 아래 3의 출처를 함께 밝혀 주세요. 상업적으로 쓰려면 각 원자료 제공 기관과 따로 협의해야 합니다.

- 판독 모델 `web/model_v*_*.wasm`, `web/charset_v*.json`, `archive/models/`
- 언어 모델 `web/lm7.gz.wasm`(경판본·완판본), `web/lm7p.gz.wasm`(필사본)
- 띄어쓰기 모델 `web/spacer.wasm`, `web/spacer_vocab.json`
- 한자 병기 사전 `web/hj_dict.json`(표기와 한자의 짝, 빈도로 고른 것. 원문 문장은 들어 있지 않습니다)
- 미리 판독한 결과 `web/pre/`

## 3. 원자료 출처
- 원문 사진: 위키미디어 공용(Wikimedia Commons)에 공개된 국립중앙도서관 소장본
- 국립국어원 「국어 역사 자료 말뭉치 2023」(KOHICO): 판독 모델의 학습용 정답, 언어 모델, 띄어쓰기 모델. 전사문과 그것을 행에 맞춘 정답 파일은 이 저장소에 넣지 않습니다.
- AI 허브(aihub.or.kr) 「옛한글 문자인식(OCR) 인공지능 학습용 데이터」: 판독 모델 학습, 필사본 언어 모델. 원본 데이터는 재배포할 수 없어 저장소에 넣지 않고 변환 코드만 둡니다. 이 데이터는 비상업적 연구·개발에만 쓸 수 있습니다.
- 한국학중앙연구원 장서각 원문 텍스트(국문장편소설·실기·궁중 기록 등)의 '표기(漢字)' 병기: 한자 병기 사전.
- 국립국어원 21세기 세종계획 역사 말뭉치(번역소설 교주본 등): 한자 병기 사전.
- 한국학중앙연구원 장서각 국문장편소설 전사문: 띄어쓰기 모델 학습. 장서각 필사본 전사: 판독 모델 학습, 필사본 언어 모델. 전사문은 저장소에 넣지 않습니다.

## 4. 함께 쓰는 프로그램
- ONNX Runtime Web (Microsoft, MIT 라이선스): 브라우저에서 모델을 실행합니다. jsDelivr에서 불러옵니다.
- NDLOCR-Lite (일본 국립국회도서관, CC BY 4.0): 필사본 행 찾기에 레이아웃 모델(DEIMv2)을 그대로 씁니다(`web/ndl_layout_*.wasm`). 이 모델에는 Meta의 DINOv3 라이선스도 함께 적용됩니다. 원문 라이선스는 `web/licenses/`에 있습니다.
- 국립국어원 우리말샘 (CC BY-SA 2.0 KR): 한자 병기 쪽에서 후보 한자어의 낱말 뜻풀이를 보여 주려고, 한자 병기 사전의 한자어를 우리말샘 오픈 API의 원어 찾기로 조회해 뜻풀이를 3개까지 모았습니다(`web/hj_gloss.json`, 160자 넘는 풀이는 줄임). 이 파일은 우리말샘과 같은 CC BY-SA 2.0 KR 조건을 따릅니다. 출처: 국립국어원 우리말샘 https://opendict.korean.go.kr
- libhangul 한자 사전 `hanja.txt` (최환진, BSD-3): 한자 병기 쪽에서 후보 한자의 글자 뜻과 음(훈음)을 보여 주려고 한 글자 항목만 뽑았습니다(`web/hj_hun.json`). 원문 라이선스는 `web/licenses/libhangul_hanja_BSD-3.txt`에 있습니다.
- Noto Serif CJK KR (Adobe·Google, SIL OFL 1.1): 옛한글이 깨져 보이는 환경(맥 사파리 등)을 위해 한글·옛한글 자모만 뽑은 글꼴(`web/oldhangul.woff2`)을 둡니다. 원문 라이선스는 `web/licenses/NotoSerifCJK_OFL.txt`에 있습니다.
- OpenOCR SVTRv2 (Topdu/OpenOCR, Apache-2.0): 지금 판독 모델(`web/model_vsvtrp7_*.wasm`)의 구조와 처음 가중치입니다. 위 자료로 다시 학습했습니다. 원문 라이선스는 `web/licenses/OpenOCR_LICENSE.txt`에 있습니다. 앞 판독 모델(10차, `web/model_v10_*.wasm`)은 되돌리기용으로 남겨 둡니다.
- GoatCounter: 쿠키 없는 익명 이용 통계.
