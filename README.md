# Panorama Generator

여러 장의 이미지를 자동으로 정합(Image Stitching)하여 하나의 큰 파노라마 이미지를 생성하는 프로그램입니다.  
이미지 간 특징점을 자동으로 매칭하고, 최적의 병합 순서를 자동으로 결정합니다.

---

## 📁 파일 구성

| 파일 | 설명 |
|---|---|
| `main.py` | **메인 기능** - BRISK 기반 이미지 스티칭 |
| `main_nn.py` | **추가 기능** - LoFTR(딥러닝) 기반 이미지 스티칭 |
| `crop_tool.py` | 스티칭에 사용할 이미지를 GUI로 크롭하는 도구 |

---

## 🛠 설치

```bash
# 기본 패키지
pip install opencv-contrib-python numpy

# NN 기반 스티칭 추가 패키지 (main_nn.py 사용 시)
pip install torch torchvision kornia
```

---

## 🖼 사용 방법

### 1. 이미지 크롭 (`crop_tool.py`)

스티칭 전에 이미지에서 원하는 영역을 GUI로 선택하여 크롭합니다.  
인접한 이미지 간에 **약 20~30% 겹치는 영역**이 포함되도록 크롭하면 좋은 결과를 얻을 수 있습니다.

```bash
# 기본 실행 (img_1.jpeg, img_2.jpeg → img_1_cropped.jpeg, img_2_cropped.jpeg)
python crop_tool.py

# 파일 직접 지정
python crop_tool.py input.jpeg output_cropped.jpeg
```

| 키 | 동작 |
|---|---|
| 마우스 드래그 | 크롭 영역 선택 |
| `Enter` / `Space` | 크롭 확정 및 저장 |
| `R` | 선택 초기화 |
| `Q` / `ESC` | 취소 |

---

### 2. 이미지 스티칭 (`main.py`)

BRISK 특징점 검출과 BruteForce-Hamming 매칭을 사용한 전통적인 방식의 스티칭입니다.

```bash
# 2장
python main.py img_1.jpeg img_2.jpeg result.jpg

# 3장 이상 (순서 자동 정렬)
python main.py img_1.jpeg img_2.jpeg img_3.jpeg result.jpg

# 출력 경로 생략 시 result.jpg로 저장
python main.py img_1.jpeg img_2.jpeg img_3.jpeg
```

**처리 과정:**
1. BRISK로 각 이미지의 특징점 및 디스크립터 추출
2. 모든 이미지 쌍의 매칭 점수 계산
3. 그리디 체인 탐색으로 최적 스티칭 순서 자동 결정
4. 호모그래피(Homography) 계산 후 순차적으로 이미지 병합
5. 수평/수직/대각 방향 자동 감지 및 캔버스 확장

---

### 3. NN 기반 이미지 스티칭 (`main_nn.py`)

**LoFTR**(Detector-Free Local Feature Matching with Transformers) 딥러닝 모델을 사용한 스티칭입니다.  
텍스처가 없거나 저조도, 반복 패턴이 있는 이미지에서 기존 방식보다 우수한 성능을 발휘합니다.

```bash
# 2장
python main_nn.py img_1.jpeg img_2.jpeg result_nn.jpg

# 3장 이상 (순서 자동 정렬)
python main_nn.py img_1.jpeg img_2.jpeg img_3.jpeg result_nn.jpg
```

> 💡 첫 실행 시 LoFTR 사전학습 가중치(~45MB)를 자동으로 다운로드합니다.  
> GPU가 있으면 자동으로 CUDA를 사용합니다.

---

## ⚖️ 방식 비교

| 항목 | `main.py` (BRISK) | `main_nn.py` (LoFTR) |
|---|---|---|
| 특징점 검출 | 핸드크래프트 (BRISK) | Transformer 기반 밀집 매칭 |
| 처리 속도 | ✅ 빠름 | ⚠️ GPU 권장 |
| 텍스처 없는 영역 | ❌ 취약 | ✅ 강인함 |
| 저조도 / 블러 | ❌ 취약 | ✅ 강인함 |
| 반복 패턴 | ❌ 오매칭 위험 | ✅ Context 활용 |
| 추가 설치 | 없음 | torch, kornia 필요 |

---

## 📌 주의사항

- 인접한 이미지 간에 **겹치는 영역**이 충분해야 스티칭이 정상적으로 동작합니다.
- 이미지는 **파노라마 방향 순서**대로 나열하지 않아도 자동 정렬됩니다.
- 이미지 장 수가 많을수록 누적 오차가 쌓일 수 있습니다.

---

## 🧪 동작 예시

### 입력 이미지 (5장, 순서 무관하게 입력)

| img_cropped_1 | img_cropped_2 | img_cropped_3 |
|:---:|:---:|:---:|
| ![](assets/img_cropped_1.jpeg) | ![](assets/img_cropped_2.jpeg) | ![](assets/img_cropped_3.jpeg) |

| img_cropped_4 | img_cropped_5 |
|:---:|:---:|
| ![](assets/img_cropped_4.jpeg) | ![](assets/img_cropped_5.jpeg) |

### 실행 명령어

```bash
python main.py img_cropped_1.jpeg img_cropped_2.jpeg img_cropped_3.jpeg img_cropped_4.jpeg img_cropped_5.jpeg result.jpg
```

### 결과 이미지

![result](assets/result.jpg)

---

### NN 방식 (LoFTR) 동작 예시

동일한 5장의 이미지를 `main_nn.py`로 스티칭한 결과입니다.

**처리 과정:**
1. LoFTR Transformer 모델로 모든 이미지 쌍의 밀집 매칭 점수 계산
2. 그리디 체인 탐색으로 최적 순서 자동 결정
3. Confidence > 0.5 매칭만 필터링 후 호모그래피 계산
4. 순차적으로 이미지 병합

#### 실행 명령어

```bash
python main_nn.py img_cropped_1.jpeg img_cropped_2.jpeg img_cropped_3.jpeg img_cropped_4.jpeg img_cropped_5.jpeg result_nn.jpg
```

#### 결과 이미지

![result_nn](assets/result_nn.jpg)

### 원본

![original](assets/img.jpeg)