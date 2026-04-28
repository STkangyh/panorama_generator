import cv2
import numpy as np
import sys
import os

# 전역 변수
drawing = False
start_x, start_y = -1, -1
end_x, end_y = -1, -1
img_display = None
img_original = None
rect_confirmed = False


def mouse_callback(event, x, y, flags, param):
    global drawing, start_x, start_y, end_x, end_y, img_display, img_original

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        start_x, start_y = x, y
        end_x, end_y = x, y

    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            end_x, end_y = x, y
            img_display = img_original.copy()
            cv2.rectangle(img_display, (start_x, start_y), (end_x, end_y), (0, 255, 0), 2)

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        end_x, end_y = x, y
        img_display = img_original.copy()
        cv2.rectangle(img_display, (start_x, start_y), (end_x, end_y), (0, 255, 0), 2)


def crop_image(img_path: str, output_path: str) -> None:
    global img_display, img_original, start_x, start_y, end_x, end_y, rect_confirmed

    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"이미지를 불러올 수 없습니다: {img_path}")

    # 화면에 맞게 축소 (최대 1280x720)
    max_w, max_h = 1280, 720
    h, w = img.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    display_w, display_h = int(w * scale), int(h * scale)

    img_original = cv2.resize(img, (display_w, display_h))
    img_display = img_original.copy()

    window_name = f"크롭 도구 - {os.path.basename(img_path)}"
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback)

    print(f"\n[ {os.path.basename(img_path)} ]")
    print("마우스로 크롭할 영역을 드래그하세요.")
    print("  Enter / Space : 크롭 확정 및 저장")
    print("  R             : 선택 초기화")
    print("  Q / ESC       : 취소 (저장 안 함)")

    while True:
        cv2.imshow(window_name, img_display)
        key = cv2.waitKey(20) & 0xFF

        if key in (13, 32):  # Enter or Space → 저장
            if start_x == end_x or start_y == end_y:
                print("영역이 선택되지 않았습니다. 먼저 드래그하세요.")
                continue

            # 실제 이미지 좌표로 역변환
            x1 = int(min(start_x, end_x) / scale)
            y1 = int(min(start_y, end_y) / scale)
            x2 = int(max(start_x, end_x) / scale)
            y2 = int(max(start_y, end_y) / scale)

            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            cropped = img[y1:y2, x1:x2]
            cv2.imwrite(output_path, cropped)
            print(f"저장 완료: {output_path}  (크기: {cropped.shape[1]}x{cropped.shape[0]})")
            rect_confirmed = True
            break

        elif key == ord('r'):  # 초기화
            start_x = start_y = end_x = end_y = -1
            img_display = img_original.copy()
            print("선택 초기화.")

        elif key in (27, ord('q')):  # ESC or Q → 취소
            print("크롭 취소.")
            break

    cv2.destroyWindow(window_name)


def main():
    if len(sys.argv) < 2:
        # 인자 없으면 기본 두 이미지 크롭
        targets = [
            ("img_1.jpeg", "img_1_cropped.jpeg"),
            ("img_2.jpeg", "img_2_cropped.jpeg"),
        ]
    else:
        # crop_tool.py <입력> <출력> 형태
        input_path = sys.argv[1]
        output_path = sys.argv[2] if len(sys.argv) > 2 else f"cropped_{os.path.basename(sys.argv[1])}"
        targets = [(input_path, output_path)]

    for input_path, output_path in targets:
        if not os.path.exists(input_path):
            print(f"파일이 존재하지 않습니다: {input_path}")
            continue
        crop_image(input_path, output_path)

    cv2.destroyAllWindows()
    print("\n모든 작업 완료.")


if __name__ == "__main__":
    main()
