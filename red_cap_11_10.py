import cv2
import numpy as np

# 画像読み込み
img = cv2.imread("red_1.jpg")
if img is None:
    raise FileNotFoundError("画像ファイルが見つかりません: red_1.jpg")

# リサイズ
scale = 800 / img.shape[1]
new_height = int(img.shape[0] * scale)
img_small = cv2.resize(img, (800, new_height))
img = img_small

# HSV変換
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

# 赤色範囲
lower_red1 = np.array([0, 100, 10])
upper_red1 = np.array([10, 255, 255])
lower_red2 = np.array([160, 100, 10])
upper_red2 = np.array([179, 255, 255])

mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
mask = cv2.bitwise_or(mask1, mask2)

# ノイズ除去
kernel = np.ones((3, 3), np.uint8)
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, kernel)



# 輪郭抽出
contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# 面積下限・上限
area_min = 500
area_max = 10000

# 円形度閾値
circularity_min = 0.7  # 完全円=1, これ以下は細長い形などを除外

for cnt in contours:
    area = cv2.contourArea(cnt)
    perimeter = cv2.arcLength(cnt, True)

    if area_min <= area <= area_max and perimeter > 0:
        circularity = 4 * np.pi * area / (perimeter ** 2)

        if circularity >= circularity_min:
            M = cv2.moments(cnt)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                print(f"赤いキャップ: 座標=({cx},{cy}), 面積={area:.2f}, 周囲長={perimeter:.2f}, 円形度={circularity:.2f}")

                # 描画
                cv2.circle(img, (cx, cy), 10, (0, 255, 0), -1)
                cv2.drawContours(img, [cnt], -1, (255, 0, 0), 5)

# 保存
cv2.imwrite("mask_output.png", mask)
cv2.imwrite("result_output.png", img)

print("検出結果を result_output.png に保存しました。")
print("マスク画像を mask_output.png に保存しました。")
