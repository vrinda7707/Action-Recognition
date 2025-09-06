import cv2
import numpy as np
import math

cap = cv2.VideoCapture(0)

while(1):
    try:
        ret, frame = cap.read()
        frame = cv2.flip(frame, 1)
        kernel = np.ones((3,3), np.uint8)

        # define region of interest (adjusted for most webcams)
        roi = frame[50:200, 50:200]

        # draw visible green rectangle
        cv2.rectangle(frame, (50,50), (200,200), (0,255,0), 2)

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        lower_skin = np.array([0,20,70], dtype=np.uint8)
        upper_skin = np.array([20,255,255], dtype=np.uint8)

        mask = cv2.inRange(hsv, lower_skin, upper_skin)
        mask = cv2.dilate(mask, kernel, iterations=4)
        mask = cv2.GaussianBlur(mask, (5,5), 100)

        contours, hierarchy = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        cnt = max(contours, key=lambda x: cv2.contourArea(x))

        epsilon = 0.0005*cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, epsilon, True)

        hull = cv2.convexHull(cnt)
        areahull = cv2.contourArea(hull)
        areacnt = cv2.contourArea(cnt)
        arearatio = ((areahull-areacnt)/areacnt)*100

        hull = cv2.convexHull(approx, returnPoints=False)
        defects = cv2.convexityDefects(approx, hull)

        l = 0
        for i in range(defects.shape[0]):
            s,e,f,d = defects[i,0]
            start = tuple(approx[s][0])
            end = tuple(approx[e][0])
            far = tuple(approx[f][0])

            a = math.dist(end, start)
            b = math.dist(far, start)
            c = math.dist(end, far)
            s_ = (a+b+c)/2
            ar = math.sqrt(max(s_*(s_-a)*(s_-b)*(s_-c), 0))
            d = (2*ar)/a if a != 0 else 0

            angle = math.acos((b**2 + c**2 - a**2)/(2*b*c)) * 57 if (2*b*c) != 0 else 0

            if angle <= 90 and d > 30:
                l += 1
                cv2.circle(roi, far, 3, [255,0,0], -1)
            cv2.line(roi, start, end, [0,255,0], 2)

        l += 1
        font = cv2.FONT_HERSHEY_SIMPLEX
        if l==1:
            if areacnt < 2000:
                cv2.putText(frame,'Put hand in the box',(0,50), font, 1, (0,0,255), 2, cv2.LINE_AA)
            else:
                if arearatio < 12:
                    cv2.putText(frame,'0',(0,50), font, 2, (0,0,255), 2, cv2.LINE_AA)
                elif arearatio < 17.5:
                    cv2.putText(frame,'Best of luck',(0,50), font, 1, (0,0,255), 2, cv2.LINE_AA)
                else:
                    cv2.putText(frame,'1',(0,50), font, 2, (0,0,255), 2, cv2.LINE_AA)
        elif l==2:
            cv2.putText(frame,'2',(0,50), font, 2, (0,0,255), 2, cv2.LINE_AA)
        elif l==3:
            if arearatio < 27:
                cv2.putText(frame,'3',(0,50), font, 2, (0,0,255), 2, cv2.LINE_AA)
            else:
                cv2.putText(frame,'ok',(0,50), font, 2, (0,0,255), 2, cv2.LINE_AA)
        elif l==4:
            cv2.putText(frame,'4',(0,50), font, 2, (0,0,255), 2, cv2.LINE_AA)
        elif l==5:
            cv2.putText(frame,'5',(0,50), font, 2, (0,0,255), 2, cv2.LINE_AA)
        else:
            cv2.putText(frame,'reposition',(10,50), font, 1, (0,0,255), 2, cv2.LINE_AA)

        cv2.imshow('mask', mask)
        cv2.imshow('frame', frame)

    except:
        pass

    k = cv2.waitKey(5) & 0xFF
    if k == 27:
        break

cv2.destroyAllWindows()
cap.release()
