import cv2
import numpy as np

def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

def apply_perspective_warp(img_array):
    if len(img_array.shape) == 3:
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY) if img_array.shape[2] == 3 else cv2.cvtColor(img_array, cv2.COLOR_RGBA2GRAY)
    else:
        gray = img_array.copy()

    # 노이즈를 줄여 미세한 내부 선 검출을 방지 (블러 강화)
    blurred = cv2.GaussianBlur(gray, (11, 11), 0)
    edged = cv2.Canny(blurred, 50, 150)

    contours, _ = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]

    screenCnt = None
    img_area = img_array.shape[0] * img_array.shape[1]

    for c in contours:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        
        if len(approx) == 4:
            # 검출된 사각형의 면적이 전체 이미지의 최소 30% 이상일 때만 문서로 인정
            if cv2.contourArea(c) > img_area * 0.3:
                screenCnt = approx
                break

    # 올바른 문서 테두리를 찾지 못했거나 너무 작은 박스만 검출된 경우 왜곡 변환을 스킵
    if screenCnt is None:
        if img_array.shape[1] > img_array.shape[0]:
            return cv2.rotate(img_array, cv2.ROTATE_90_CLOCKWISE)
        return img_array

    pts = screenCnt.reshape(4, 2)
    rect = order_points(pts)
    (tl, tr, br, bl) = rect

    widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    maxWidth = max(int(widthA), int(widthB))

    heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    maxHeight = max(int(heightA), int(heightB))

    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]], dtype="float32")

    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(img_array, M, (maxWidth, maxHeight))
    
    if warped.shape[1] > warped.shape[0]:
        warped = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)
        
    return warped

def apply_clahe(gray_img, clip_limit=2.0, tile_size=8):
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    return clahe.apply(gray_img)

def apply_denoising(gray_img, h=25):
    return cv2.fastNlMeansDenoising(gray_img, None, h, 7, 21)

def apply_sharpening(gray_img, intensity):
    a = intensity
    kernel = np.array([[-a, -a, -a], 
                       [-a, 1 + 8*a, -a], 
                       [-a, -a, -a]])
    return cv2.filter2D(gray_img, -1, kernel)

def apply_adaptive_binarization(gray_img, block_size=31, C=-5):
    if block_size % 2 == 0:
        block_size += 1
    return cv2.adaptiveThreshold(gray_img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block_size, C)