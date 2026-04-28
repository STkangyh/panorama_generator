"""
NN 기반 이미지 스티칭 (LoFTR - Detector-Free Local Feature Matching)
kornia 라이브러리의 LoFTR Transformer 모델로 특징점 매칭 수행

설치:
    pip install kornia kornia-rs torch torchvision
"""

import sys
import numpy as np
import cv2 as cv
import torch
import kornia
import kornia.feature as KF


# ── 유틸 함수 ────────────────────────────────────────────────────

def load_image_tensor(path: str, device: torch.device) -> tuple:
    """이미지를 로드하여 LoFTR 입력용 그레이스케일 텐서와 원본 BGR 이미지 반환"""
    img_bgr = cv.imread(path)
    assert img_bgr is not None, f"이미지를 불러올 수 없습니다: {path}"
    img_gray = cv.cvtColor(img_bgr, cv.COLOR_BGR2GRAY)
    tensor = torch.from_numpy(img_gray).float()[None, None] / 255.0  # (1, 1, H, W)
    return img_bgr, tensor.to(device)


def match_loftr(matcher, tensor1: torch.Tensor, tensor2: torch.Tensor) -> tuple:
    """LoFTR로 두 이미지의 매칭 포인트 반환"""
    with torch.no_grad():
        input_dict = {"image0": tensor1, "image1": tensor2}
        correspondences = matcher(input_dict)

    pts1 = correspondences["keypoints0"].cpu().numpy()  # (N, 2)
    pts2 = correspondences["keypoints1"].cpu().numpy()  # (N, 2)
    confidence = correspondences["confidence"].cpu().numpy()  # (N,)

    # confidence 기준 필터링
    mask = confidence > 0.5
    return pts1[mask], pts2[mask], confidence[mask]


def match_score_nn(matcher, tensor1: torch.Tensor, tensor2: torch.Tensor) -> int:
    """매칭 점수(좋은 매칭 수) 반환"""
    pts1, pts2, _ = match_loftr(matcher, tensor1, tensor2)
    return len(pts1)


def stitch_two(img1: np.ndarray, img2: np.ndarray,
               pts1: np.ndarray, pts2: np.ndarray) -> np.ndarray:
    """
    두 이미지와 대응점으로 스티칭 수행.
    수평/수직/대각 방향 모두 지원 (바운딩 박스 기반 캔버스 계산).
    """
    H, _ = cv.findHomography(pts2, pts1, cv.RANSAC, 5.0)
    if H is None:
        raise RuntimeError("호모그래피 계산 실패 - 매칭 점수가 너무 낮습니다.")

    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]

    # img2 모서리를 H로 변환하여 전체 바운딩 박스 계산
    corners_img2 = np.float32([[0, 0], [w2, 0], [w2, h2], [0, h2]]).reshape(-1, 1, 2)
    corners_img1 = np.float32([[0, 0], [w1, 0], [w1, h1], [0, h1]]).reshape(-1, 1, 2)
    corners_transformed = cv.perspectiveTransform(corners_img2, H)

    all_corners = np.concatenate([corners_img1, corners_transformed], axis=0)
    x_min, y_min = np.int32(all_corners.min(axis=0).ravel())
    x_max, y_max = np.int32(all_corners.max(axis=0).ravel())

    offset_x = -min(0, x_min)
    offset_y = -min(0, y_min)

    T = np.array([[1, 0, offset_x],
                  [0, 1, offset_y],
                  [0, 0, 1]], dtype=np.float64)

    out_w, out_h = x_max - x_min, y_max - y_min
    img_merged = cv.warpPerspective(img2, T @ H, (out_w, out_h))

    # img2가 없는 픽셀에만 img1을 채워 넣음
    roi = img_merged[offset_y:offset_y + h1, offset_x:offset_x + w1]
    mask = (roi.sum(axis=2) == 0)
    roi[mask] = img1[mask]

    direction = "수직" if abs(y_min) > abs(x_min) else "수평"
    print(f"    → 방향: {direction}, 매칭 점수: {len(pts1)}개")

    return img_merged


def auto_sort_images(tensors: list, matcher) -> list:
    """매칭 점수로 자동 순서 정렬 (그리디 체인 탐색)"""
    n = len(tensors)
    print("이미지 쌍 간 매칭 점수 계산 중...")
    score_matrix = np.zeros((n, n), dtype=int)
    for i in range(n):
        for j in range(i + 1, n):
            s = match_score_nn(matcher, tensors[i], tensors[j])
            score_matrix[i][j] = s
            score_matrix[j][i] = s
            print(f"  img{i+1} <-> img{j+1} : {s}개")

    best_pair = np.unravel_index(np.argmax(score_matrix), score_matrix.shape)
    chain = list(best_pair)
    remaining = set(range(n)) - set(chain)

    while remaining:
        best_score, best_idx, best_side = -1, None, None
        for idx in remaining:
            ls = score_matrix[idx][chain[0]]
            rs = score_matrix[chain[-1]][idx]
            if ls > best_score:
                best_score, best_idx, best_side = ls, idx, 'left'
            if rs > best_score:
                best_score, best_idx, best_side = rs, idx, 'right'
        if best_side == 'left':
            chain.insert(0, best_idx)
        else:
            chain.append(best_idx)
        remaining.remove(best_idx)

    return chain


def resize_to_width(img: np.ndarray, width: int) -> np.ndarray:
    h, w = img.shape[:2]
    return cv.resize(img, (width, max(1, int(h * width / w))))


def hstack_padded(imgs: list) -> np.ndarray:
    max_h = max(img.shape[0] for img in imgs)
    padded = []
    for img in imgs:
        h, w = img.shape[:2]
        pad = np.zeros((max_h, w, 3), dtype=np.uint8)
        pad[:h] = img
        padded.append(pad)
    return np.hstack(padded)


# ── 메인 ─────────────────────────────────────────────────────────

if len(sys.argv) < 3:
    print("Usage: python main_nn.py <img1> <img2> [img3 ...] [output]")
    print("Example: python main_nn.py img_1.jpeg img_2.jpeg img_3.jpeg result_nn.jpg")
    sys.exit(1)

args = sys.argv[1:]
img_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp')
if not args[-1].lower().endswith(img_extensions):
    output_path = args[-1]
    img_paths = args[:-1]
else:
    output_path = "result_nn.jpg"
    img_paths = args

if len(img_paths) < 2:
    print("이미지를 최소 2장 이상 입력하세요.")
    sys.exit(1)

# 디바이스 설정
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"디바이스: {device}")

# LoFTR 모델 로드
print("LoFTR 모델 로딩 중...")
matcher = KF.LoFTR(pretrained='indoor').to(device).eval()
print("모델 로드 완료")

# 이미지 로드
print(f"\n이미지 {len(img_paths)}장 로드 중...")
images, tensors = [], []
for path in img_paths:
    img, tensor = load_image_tensor(path, device)
    images.append(img)
    tensors.append(tensor)
    print(f"  {path} → {img.shape[1]}x{img.shape[0]}")

# 자동 순서 정렬
print()
order = auto_sort_images(tensors, matcher)
print(f"\n자동 정렬 순서: {[img_paths[i] for i in order]}")

# 순차 스티칭
print("\n스티칭 시작...")
result = images[order[0]]
result_gray = cv.cvtColor(result, cv.COLOR_BGR2GRAY)
result_tensor = torch.from_numpy(result_gray).float()[None, None].to(device) / 255.0

for step in range(1, len(order)):
    idx = order[step]
    print(f"  [{step}/{len(order)-1}] {img_paths[order[step-1]]} + {img_paths[idx]} 병합 중...")

    pts1, pts2, conf = match_loftr(matcher, result_tensor, tensors[idx])
    if len(pts1) < 4:
        print(f"  ⚠️  매칭 점수 부족 ({len(pts1)}개). 건너뜁니다.")
        continue

    result = stitch_two(result, images[idx], pts1, pts2)

    # 다음 스텝을 위해 result 텐서 재생성
    result_gray = cv.cvtColor(result, cv.COLOR_BGR2GRAY)
    result_tensor = torch.from_numpy(result_gray).float()[None, None].to(device) / 255.0

# 결과 저장 및 표시
cv.imwrite(output_path, result)
print(f"\n스티칭 완료! 결과 저장: {output_path} ({result.shape[1]}x{result.shape[0]})")

originals = hstack_padded([images[i] for i in order])
row1 = resize_to_width(originals, result.shape[1])
merge = np.vstack((row1, result))

cv.imshow('NN Image Stitching (LoFTR)', merge)
cv.waitKey(0)
cv.destroyAllWindows()
