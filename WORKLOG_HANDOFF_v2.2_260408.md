# Touch Sensitivity Tool v2.2 Handoff

## 작업 경로
- 프로젝트 루트: `G:\franch76\python\Touch sensitivity tool_v2.2`
- 주요 수정 파일:
  - `TouchSensAnalysisTool.py`
  - `touch_sens/analysis.py`

## 이슈 배경
- `reading` 기준 분석에서 `08/09` 사이즈 데이터가 `contact_duration_ms=0`으로 잡혀 `plateau_signal=[]`가 반복됨.
- 원인: 기존 `sigma` 기반 임계(`contact_level`)가 신호 최대값보다 높아지는 케이스 발생.

## 적용한 로직 변경

### 1) Contact 검출 fallback 추가 (`touch_sens/analysis.py`)
- 기존 1차 검출 유지:
  - `sigma` 기반 threshold + `MIN_RUN`
- 실패 시 fallback 순서:
  1. 드리프트 보정(`rolling median`) 후 `sigma` 재검출
  2. 분위수 threshold(`q`) 기반 검출
- 추가/변경 함수:
  - `_mask_from_threshold(...)`
  - `build_contact_mask(..., enable_fallback, fallback_quantile, fallback_window) -> (mask, level, mode)`
  - `analyze_series(...)` 인자 확장:
    - `contact_level_override`
    - `contact_mode_override`
    - `contact_fallback_enabled`
    - `contact_fallback_quantile`
- 결과 메트릭에 `contact_mode` 추가:
  - 예: `sigma`, `drift_sigma`, `quantile_0.85`, `override`

### 2) 메인 파이프라인 연동 (`TouchSensAnalysisTool.py`)
- `_reading_contact_mask(...)` 반환값 확장:
  - `mask`, `level`, `mode`
- `analyze_folder(...)` 시그니처 확장:
  - `contact_fallback_enabled: bool = True`
  - `contact_fallback_quantile: float = 0.85`
- `analyze_series(...)` 호출 시 fallback 인자 전달.
- row 기록 컬럼에 `contact_mode` 추가.
- `raw_summary.csv`에 `contact_mode` 컬럼 포함.

### 3) UI 반영 (`TouchSensAnalysisTool.py`)
- `Contact` 영역에 새 옵션 추가:
  - `fallback` 체크박스 (기본 `True`)
  - `q` 콤보박스 (`0.80`, `0.85`, `0.90`, `0.95`; 기본 `0.85`)
- 실행 시 `analyze_folder(...)`로 전달되도록 연결.
- 레이아웃 수정:
  - `Descriptive`/`Contact` 옵션을 2번째 줄(`options_frame2`)로 분리해 화면에서 잘림 방지.

### 4) 폰트 경고 개선
- `findfont not found` 대응:
  - `_pick_font_family()`로 설치된 폰트 중 우선순위 선택
  - 미존재 시 `DejaVu Sans` fallback

## 검증 결과
- `python -m py_compile` 통과:
  - `TouchSensAnalysisTool.py`
  - `touch_sens/analysis.py`
- GUI 위젯 스캔에서 반영 확인:
  - `Contact`, `fallback`, `q` 존재
- 샘플 파일 검증:
  - `068_Cu_09_Na.csv` + `contact_basis=reading`에서
  - `contact_mode=quantile_0.85`로 contact 검출 확인
- 참고:
  - QC는 별도 기준(`min_plateau_ms`, `min_snr`)이므로 contact 검출과 무관하게 실패 가능.

## 현재 Git 상태
- 수정됨:
  - `TouchSensAnalysisTool.py`
  - `touch_sens/analysis.py`

## 다음 작업 권장
1. 실제 데이터셋에서 `fallback on/off`, `q`(0.80~0.95) 민감도 비교
2. `08/09` 데이터의 `contact_mode`, `contact_duration_ms`, `plateau_duration_ms`, `qc_reason` 비교 검토
3. 필요 시 QC 기준(`min_plateau_ms`, `min_snr`)을 재료/사이즈별로 분기 적용
