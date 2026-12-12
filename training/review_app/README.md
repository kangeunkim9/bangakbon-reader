# 정답 검토 웹 앱 (폰에서 보기)

검증 작품 정답의 의심 자리를 폰에서 행 그림과 함께 보고 고르는 Google Apps Script 웹 앱입니다.
원문 그림과 정답은 저장소 주인의 구글 드라이브 안에만 있고, 웹 앱은 '나만' 볼 수 있게 배포합니다.

1. Colab에서 그림과 목록을 뽑습니다.
   `GR_KIND='정답에 빠진 행'; exec(requests.get(RAW + 'training/probes/gt_review_export.py').text)`
   드라이브 `8_검증용_작품/정답_검토_그림/`과 `정답_검토_목록.json`이 생깁니다.
2. script.google.com에서 새 프로젝트를 만들고 `Code.gs`와 `index.html`(HTML 파일, 이름 `index`)을 붙여 넣습니다.
3. 배포 > 새 배포 > 웹 앱. 실행 계정은 '나', 액세스 권한은 '나만'. 받은 주소를 폰에서 엽니다.

고른 것은 `8_검증용_작품/정답_검토_결과.json`에 쌓입니다. Colab 검토 창(`training/probes/gt_review.py`)과 같은 파일이라 어느 쪽에서 봐도 이어집니다.
