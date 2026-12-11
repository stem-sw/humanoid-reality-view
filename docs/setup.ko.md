# 거실 실험 실행 안내

이 저장소는 Thor에서 수행한 최종 거실 실험의 코드와 결과를 정리한 것이다. 새 컴퓨터에서 GPU 드라이버·Isaac Sim·ONNX Runtime까지 자동 설치하는 패키지는 아니다. 기존 서비스와 별도로 실행하며, 생성 지도와 USD는 로컬에서 만든다.

별도 저장소 폴더에서 자산 다운로드·전체 지도 재생성·USD 생성·18시점 화질 평가를 확인했다. 구체적인 검증 범위는 [검증 기록](validation.ko.md)에 있다.

## 1. 환경과 자산

Linux, Python 3.12, C 컴파일러와 Make, NVIDIA EGL, Isaac Sim 6.1을 준비한다. 평가 이미지의 한글 표시는 Noto CJK 글꼴이 필요하다. 동영상 생성 보조 함수를 사용할 때는 `ffmpeg`도 필요하다.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/download_assets.py --sonic
```

로봇 XML·메시와 GEAR-SONIC 가중치를 지정된 원본 버전에서 내려받고 SHA-256을 확인한다. `--sonic`을 생략하면 로봇 자산만 내려받는다. 외부 자료의 이용 조건은 [THIRD_PARTY.md](../THIRD_PARTY.md)에 있다.

SONIC 실행에는 이 Python 환경과 GPU에 호환되는 **CUDA ONNX Runtime**이 필요하다. Thor는 ARM64 플랫폼이므로 일반 x86용 패키지를 그대로 설치하면 안 된다. 실험은 별도로 준비한 CUDA Runtime/ONNX Runtime을 `PYTHONPATH`와 `LD_LIBRARY_PATH`로 연결해 수행했다. 해당 바이너리는 재배포하지 않는다. 환경 설치 후 아래 항목에 `CUDAExecutionProvider`가 있어야 한다. 실제 모델을 로드할 때도 CUDA 공급자 초기화 성공을 검사한다.

```bash
.venv/bin/python -c 'import onnxruntime as o; print(o.__version__, o.get_available_providers())'
```

CPU ONNX Runtime으로도 실행 경로를 확인할 수 있지만, `G1_SONIC_DEVICE=cpu`로 명시해야 한다. CPU 실행에는 README의 실시간 결과를 적용할 수 없다.

## 2. RGB 지도 생성

```bash
bash scripts/build_map.sh
```

기본 RGB 스테레오 87쌍을 촬영하고 시차→복셀 융합 지도를 만든다. 바닥 텍스처와 테이블·장난감·소파 근접 조사 128쌍의 TSDF를 구성한다. 결과는 `work/g1-rv/living_object_details.npz`와 `living_floor_texture.npz`다. 카메라 위치는 시뮬레이터에서 알고 있는 값을 사용하며, 정답 깊이나 정답 마스크는 지도 입력에 사용하지 않는다. 지도는 매 프레임 재생성하지 않는다.

화질 평가는 별도로 실행한다. 이 단계는 복원 결과와 비교할 정답 RGB·사물 마스크를 시뮬레이터에서 만든다.

```bash
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python work/g1-rv/evaluate_object_details.py
```

## 3. SONIC + PhysX + 대시보드

```bash
export ISAAC_SIM_PATH=/path/to/isaac-sim
bash scripts/start_living.sh
```

Isaac Sim의 `python.sh`가 있는 디렉터리를 지정한다. 실행기는 USD를 생성하고, 전용 Unix 소켓의 PhysX 서버를 시작한 뒤 대시보드를 실행한다. 기본 주소는 `http://127.0.0.1:18722`이며, 종료는 Ctrl+C다. `G1_PYTHON`으로 준비된 다른 Python 실행 파일을 지정할 수 있다. 동일한 소켓의 서버가 있으면 덮어쓰지 않고 중단한다.

지도에서 목표를 선택하고 보행을 시작한다. Reality View를 드래그해 좌우 회전하고 확대할 수 있다. 아래의 8뷰는 고정 RGB 카메라 입력이다. 기본 물리 스텝은 500 Hz, 보행 제어 목표는 50 Hz, 센서/주 루프는 시뮬레이션 시간 기준 80 ms다. 각 주기는 벽시계 처리율과 다르다.

## 4. Windows에서 보기

Windows PC에서 Linux GPU 호스트로 SSH 연결할 수 있다면 포트 전달로 접속한다.

```powershell
ssh -L 18722:127.0.0.1:18722 USER@GPU_HOST
```

Windows 브라우저에서 `http://localhost:18722`를 연다. SSH 창은 켜 둔다. 동일 네트워크/VPN의 호스트 주소로 직접 접속하려면 서버 실행 시 `G1_DASHBOARD_HOST`를 해당 호스트 IP로 지정하고, 실행 로그에 출력되는 `/join/...` 주소를 사용한다. 접속 키는 저장소가 아닌 사용자 상태 디렉터리에 생성된다.

## 재현 범위

시뮬레이터의 월드 좌표·관절 상태, 정확한 카메라 보정, 알려진 카트·마커 형상, 정적 가구와 카트 이동 통로를 전제로 한다. 이동 카트는 거실 시각화 장면에서 주어진 경로를 움직이고 RGB 마커 추적으로 표시되며, 경로 계획은 그 통로 전체를 회피한다. 카트와 로봇의 접촉 반응까지 검증한 실험이 아니다.

공유 코드에는 이전 조작 실험용 보조 함수가 남아 있다. `scripts/start_living.sh`의 거실·Dex3·SONIC 설정이 이 저장소에서 제공하는 실행 범위다. `GR00T`, 사과 집기, Decoupled WBC용 모델이나 연구실 확장 자산은 설치하지 않는다.
