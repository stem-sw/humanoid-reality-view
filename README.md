# Humanoid Reality View

**RGB 스테레오로 만든 실내 지도 위에 보행하는 휴머노이드와 이동 카트를 합성하는 자유시점 대시보드.** 메타버스컴퓨팅 기말 프로젝트의 최종 거실 실험을 정리한 저장소다.

지도에서 목표를 클릭하면 Unitree G1이 SONIC으로 보행한다. 사용자는 조감도를 360° 돌릴 수 있고, 아래에는 머리의 8방향 RGB 입력이 표시된다.

[![최종 시연 미리보기](media/demo-preview.jpg)](media/living-demo.mp4)

▶ **[최종 시연 영상 · 35초](media/living-demo.mp4)** · [설치와 실행](docs/setup.ko.md)

## 구현 방법

```mermaid
flowchart LR
  A[사전 RGB 스테레오 조사] --> B[SGBM 깊이 추정]
  B --> C[복셀 융합 · 사물 근접 TSDF]
  C --> D[정적 스플랫 지도]
  E[보행 중 8방향 RGB] --> F[ArUco 다중 카메라 추적]
  F --> G[카트 자세]
  H[목표 클릭 · 경로 계획] --> I[SONIC GPU 추론]
  I --> J[Isaac Sim PhysX]
  J --> K[로봇 자세 · 관절각]
  D --> L[자체 OpenGL 자유시점 렌더러]
  G --> L
  K --> L
  L --> M[Reality View 대시보드]
```

- **배경:** 보정된 RGB 스테레오의 시차를 사용한다. 지도 생성에 시뮬레이터 정답 깊이를 쓰지 않는다. 기본 지도 87쌍에 사물 근접 조사 128쌍을 추가했다.
- **렌더링:** 자체 OpenGL 스플랫 렌더러다. DashSplat을 그대로 실행한 결과나, 영상 손실로 최적화한 정식 3DGS 학습 결과는 아니다.
- **동적 객체:** 알려진 형상의 카트에 부착한 마커를 RGB에서 검출해 자세를 추정한다. 로봇은 PhysX의 자세·관절각과 알려진 G1/Dex3 모델로 표시한다.
- **제어:** GEAR-SONIC v1.1의 planner/encoder/decoder를 CUDA로 실행한다. 최종 거실 보행에는 GR00T VLA 추론을 사용하지 않는다.
- **시뮬레이션:** Isaac Sim 6.1 PhysX가 물리를 계산하고 MuJoCo 3.9가 같은 상태의 RGB를 그린다. Reality View 배경은 별도의 복원 지도에서 렌더링한다.

## 실행 조건

정적 배경은 RGB 스테레오로 복원한다. 카메라 보정·촬영 자세, 로봇의 자세·관절각, 카트와 마커 형상, 가구 배치와 카트 통로는 알고 있다고 가정한다. 저텍스처 면과 가려진 영역에는 복원 오차가 남는다. 보고서는 PDF 제출 자료로 별도 관리한다.

## 저장소 구성

| 경로 | 내용 |
| --- | --- |
| `work/g1-rv/` | RGB 지도 복원, 추적, 스플랫·가림 렌더링, 평가 |
| `work/g1-vla/` | SONIC 보행, 목표 경로, 대시보드 서버, 시점 제어 |
| `work/g1-isaac/` | USD 변환, PhysX 서버와 상태 전달 |
| `outputs/g1_command_dashboard/living.html` | 목표 선택·8뷰·Reality View UI |
| `scripts/` | 외부 자산 다운로드, 지도 생성, 거실 실행 |
| `assets/` | 장면 템플릿, 버전·해시가 고정된 다운로드 목록, 라이선스 |
| `docs/`, `results/`, `media/` | 실행 안내, 측정 원본, 시연과 비교 이미지 |

실험 코드의 기존 상대 경로를 유지했다. 공유 모듈에는 이전 조작 실험의 보조 함수가 남아 있지만 공개 실행 경로는 거실 SONIC 보행이다. 연구실 확장 실험은 포함하지 않았다. 대형 모델, 원시 촬영 데이터, 생성 지도, Isaac Sim 설치본은 저장소에 넣지 않고 별도 다운로드·재생성한다.

## 실행

Linux, NVIDIA GPU/EGL, Python 3.12와 Isaac Sim이 필요하다. **Thor의 CUDA ONNX Runtime은 플랫폼에 맞춰 별도 준비해야 한다.** 설치·검증 순서와 Windows 접속 방법은 [실행 안내](docs/setup.ko.md)에 있다.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/download_assets.py --sonic
# 이 환경에 호환되는 CUDA ONNX Runtime 설치 후:
bash scripts/build_map.sh
ISAAC_SIM_PATH=/path/to/isaac-sim bash scripts/start_living.sh
```

프로젝트 코드는 저장소의 [Apache-2.0 라이선스](LICENSE)를 따른다. 로봇 자산과 외부 모델에는 각각의 조건이 적용된다. [외부 자료 및 라이선스](THIRD_PARTY.md)를 참고한다.
