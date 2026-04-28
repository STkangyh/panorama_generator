import numpy as np
import cv2 as cv
import sys


def extract_features(img):
    """BRISK로 특징점과 디스크립터 추출"""
    fdetector = cv.BRISK_create()
    keypoints, descriptors = fdetector.detectAndCompute(img, None)
    return keypoints, descriptors


def match_score(des1, des2):
    """두 디스크립터 간 매칭 점수(인라이어 수) 반환"""
    fmatcher = cv.DescriptorMatcher_create('BruteForce-Hamming')
    matches = fmatcher.match(des1, des2)
    return len(matches), matches


def stitch_two(img1, img2, kp1, kp2, matches):
    """두 이미지를 스티칭하여 병합 이미지 반환 (수평/수직/대각 방향 모두 지원)"""
    pts1 = np.array([kp1[m.queryIdx].pt for m in matches], dtype=np.float32)
    pts2 = np.array([kp2[m.trainIdx].pt for m in matches], dtype=np.float32)

    H, inlier_mask = cv.findHomography(pts2, pts1, cv.RANSAC)
    if H is None:
        raise RuntimeError("호모그래피 계산 실패")

    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]

    # img2의 네 모서리를 H로 변환하여 캔버스 범위 계산
    corners_img2 = np.float32([[0, 0], [w2, 0], [w2, h2], [0, h2]]).reshape(-1, 1, 2)
    corners_transformed = cv.perspectiveTransform(corners_img2, H)

    # img1 모서리 + 변환된 img2 모서리로 전체 바운딩 박스 계산
    corners_img1 = np.float32([[0, 0], [w1, 0], [w1, h1], [0, h1]]).reshape(-1, 1, 2)
    all_corners = np.concatenate([corners_img1, corners_transformed], axis=0)

    x_min, y_min = np.int32(all_corners.min(axis=0).ravel())
    x_max, y_max = np.int32(all_corners.max(axis=0).ravel())

    # 음수 좌표를 보정하는 이동 행렬
    offset_x, offset_y = -min(0, x_min), -min(0, y_min)
    T = np.array([[1, 0, offset_x],
                  [0, 1, offset_y],
                  [0, 0, 1]], dtype=np.float64)

    out_w = x_max - x_min
    out_h = y_max - y_min

    # img2를 워핑
    img_merged = cv.warpPerspective(img2, T @ H, (out_w, out_h))

    # img2가 없는(검은) 픽셀에만 img1을 채워 넣음
    roi = img_merged[offset_y:offset_y + h1, offset_x:offset_x + w1]
    mask = (roi.sum(axis=2) == 0)
    roi[mask] = img1[mask]

    direction = "수직" if abs(y_min) > abs(x_min) else "수평"
    print(f"    → 스티칭 방향: {direction} (offset x={offset_x}, y={offset_y})")

    return img_merged, inlier_mask, H


def auto_sort_images(images, kps, dess):
    """
    매칭 점수를 기반으로 이미지를 파노라마 순서로 자동 정렬.
    그리디 체인 탐색: 양 끝에서 가장 잘 매칭되는 이미지를 붙여 나감.
    """
    n = len(images)
    if n == 1:
        return [0]

    # 모든 쌍의 매칭 점수 계산
    print("이미지 쌍 간 매칭 점수 계산 중...")
    score_matrix = np.zeros((n, n), dtype=int)
    match_cache = {}
    for i in range(n):
        for j in range(i + 1, n):
            s, m = match_score(dess[i], dess[j])
            score_matrix[i][j] = s
            score_matrix[j][i] = s
            match_cache[(i, j)] = m
            match_cache[(j, i)] = m
            print(f"  img{i+1} <-> img{j+1} : {s}개 매칭")

    # 그리디 체인: 가장 낮은 매칭 점수를 가진 쌍을 양 끝으로 시작
    # 가장 높은 매칭을 가진 쌍을 체인의 시작으로 설정
    best_pair = np.unravel_index(np.argmax(score_matrix), score_matrix.shape)
    chain = list(best_pair)  # [left_end, right_end]
    remaining = set(range(n)) - set(chain)

    while remaining:
        best_score = -1
        best_idx = None
        best_side = None  # 'left' or 'right'

        for idx in remaining:
            # 왼쪽 끝에 붙이는 경우
            left_score = score_matrix[idx][chain[0]]
            # 오른쪽 끝에 붙이는 경우
            right_score = score_matrix[chain[-1]][idx]

            if left_score > best_score:
                best_score = left_score
                best_idx = idx
                best_side = 'left'
            if right_score > best_score:
                best_score = right_score
                best_idx = idx
                best_side = 'right'

        if best_side == 'left':
            chain.insert(0, best_idx)
        else:
            chain.append(best_idx)
        remaining.remove(best_idx)

    return chain, match_cache, score_matrix


def resize_to_width(img, width):
    h, w = img.shape[:2]
    new_h = max(1, int(h * width / w))
    return cv.resize(img, (width, new_h))


def hstack_images(imgs):
    """높이가 다른 이미지들을 패딩으로 맞춰 가로로 합침"""
    max_h = max(img.shape[0] for img in imgs)
    padded = []
    for img in imgs:
        h, w = img.shape[:2]
        pad = np.zeros((max_h, w, 3), dtype=np.uint8)
        pad[:h] = img
        padded.append(pad)
    return np.hstack(padded)


# ── CLI 인자 처리 ──────────────────────────────────────────────
if len(sys.argv) < 3:
    print("Usage: python main.py <img1> <img2> [img3 ...] [output]")
    print("Example: python main.py img_1.jpeg img_2.jpeg img_3.jpeg result.jpg")
    sys.exit(1)

# 마지막 인자가 이미지 파일이 아닌 경우 출력 경로로 사용
args = sys.argv[1:]
img_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp')
if not args[-1].lower().endswith(img_extensions):
    output_path = args[-1]
    img_paths = args[:-1]
else:
    output_path = "result.jpg"
    img_paths = args

if len(img_paths) < 2:
    print("이미지를 최소 2장 이상 입력하세요.")
    sys.exit(1)

# ── 이미지 로드 및 특징점 추출 ────────────────────────────────
print(f"이미지 {len(img_paths)}장 로드 중...")
images, kps, dess = [], [], []
for path in img_paths:
    img = cv.imread(path)
    assert img is not None, f"이미지를 불러올 수 없습니다: {path}"
    kp, des = extract_features(img)
    images.append(img)
    kps.append(kp)
    dess.append(des)
    print(f"  {path} → 특징점 {len(kp)}개")

# ── 자동 순서 정렬 ────────────────────────────────────────────
if len(images) == 2:
    order = [0, 1]
    _, match_cache, _ = auto_sort_images(images, kps, dess)
else:
    order, match_cache, score_matrix = auto_sort_images(images, kps, dess)

print(f"\n자동 정렬 순서: {[img_paths[i] for i in order]}")

# ── 순차 스티칭 ───────────────────────────────────────────────
print("\n스티칭 시작...")
result = images[order[0]]
result_kp, result_des = kps[order[0]], dess[order[0]]

for step in range(1, len(order)):
    idx = order[step]
    print(f"  [{step}/{len(order)-1}] {img_paths[order[step-1]]} + {img_paths[idx]} 병합 중...")

    # 현재 result와 다음 이미지의 매칭 계산
    _, matches = match_score(result_des, dess[idx])
    result, inlier_mask, H = stitch_two(result, images[idx], result_kp, kps[idx], matches)

    # 병합된 이미지의 특징점 재추출
    result_kp, result_des = extract_features(result)

# ── 결과 저장 및 표시 ─────────────────────────────────────────
cv.imwrite(output_path, result)
print(f"\n스티칭 완료! 결과 저장: {output_path} ({result.shape[1]}x{result.shape[0]})")

# 원본 이미지들을 나란히 표시 (상단) + 결과 (하단)
originals = hstack_images([images[i] for i in order])
target_w = result.shape[1]
row1 = resize_to_width(originals, target_w)
merge = np.vstack((row1, result))

cv.imshow('Planar Image Stitching', merge)
cv.waitKey(0)
cv.destroyAllWindows()