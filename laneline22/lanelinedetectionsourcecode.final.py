import cv2
import numpy as np
import matplotlib.pyplot as plt


def canny(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray,(5,5),0)
    canny = cv2.Canny(blur, 75 ,200)
    return canny

def ROI(image):
    height, width = image.shape[:2]

    polygon = np.array([[
        (100, height),
        (width - 100, height),
        (int(width * 0.6), int(height * 0.6)),
        (int(width * 0.4), int(height * 0.6))
    ]], np.int32)

    mask = np.zeros_like(image)
    cv2.fillPoly(mask, polygon, 255)
    return cv2.bitwise_and(image, mask)


def display_line(image, lines):
    line_image = np.zeros_like(image)
    if lines is not None:
        for line in lines:
            x1,y1,x2,y2 = line.reshape(4)
            cv2.line(line_image, (x1,y1), (x2,y2), (0,255,0), 12)
    return line_image      

def coordinates(image, line_parameters):
    slope, intercept = line_parameters
    y1 = image.shape[0]
    y2 = int(y1*(3/5))
    x1 = int((y1-intercept)/slope)
    x2 = int((y2 - intercept)/ slope)
    return np.array([x1,y1,x2,y2])

def average_slope(image, lines):
    if lines is None:
        return None

    left_fit = []
    right_fit = []

    for line in lines:
        x1, y1, x2, y2 = line.reshape(4)
        slope, intercept = np.polyfit((x1, x2), (y1, y2), 1)

        if abs(slope) < 0.5:
            continue

        if slope < 0:
            left_fit.append((slope, intercept))
        else:
            right_fit.append((slope, intercept))

    lane_lines = []

    if len(left_fit) > 0:
        left_avg = np.average(left_fit, axis=0)
        lane_lines.append(coordinates(image, left_avg))


    if len(right_fit) > 0:
        right_avg = np.average(right_fit, axis=0)
        lane_lines.append(coordinates(image, right_avg))

    if len(lane_lines) == 0:
        return None

    return np.array(lane_lines)


cap = cv2.VideoCapture('test_video.mp4')
while (cap.isOpened()):
    _, frame = cap.read()
    canny_image = canny(frame)
    cropped_image = ROI(canny_image)
    # lines = cv2.HoughLinesP(cropped_image, 2, np.pi/100, 100, np.array([]), 40, 5)
    lines = cv2.HoughLinesP(
    cropped_image,
    rho=2,
    theta=np.pi / 180,
    threshold=50,
    minLineLength=80,
    maxLineGap=150
)
    average_lines = average_slope(frame, lines)
    line_image = display_line(frame, average_lines)
    final_image = cv2.addWeighted(frame, 0.8, line_image, 1, 1)
    cv2.imshow("Result",final_image)
    if cv2.waitKey(1) == ord('q'):
      break
cap.release()
cv2.destroyAllWindows()