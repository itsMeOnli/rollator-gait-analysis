import cv2
from rtmlib import BodyWithFeet, draw_skeleton

model = BodyWithFeet(mode='balanced', backend='onnxruntime', device='cpu')

img = cv2.imread('walk.jpg')
keypoints, scores = model(img)
# keypoints: (N, 26, 2) pixel x,y
# scores:    (N, 26) from 0 to 1

out = draw_skeleton(img.copy(), keypoints, scores, kpt_thr=0.3)
cv2.imwrite('walk_pose.jpg', out)
