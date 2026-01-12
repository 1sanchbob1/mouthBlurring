import cv2

# Load cascades (must be in same folder)
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
mouth_cascade = cv2.CascadeClassifier("haarcascade_smile.xml")

cap = cv2.VideoCapture("sanch.mp4")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        # Face ROI
        face_gray = gray[y:y+h, x:x+w]
        face_color = frame[y:y+h, x:x+w]

        # Detect mouth (smile)
        mouths = mouth_cascade.detectMultiScale(
            face_gray,
            scaleFactor=1.7,
            minNeighbors=20
        )

        for (mx, my, mw, mh) in mouths:
            # Mouth region (ROI)
            mouth_roi = face_color[my:my+mh, mx:mx+mw]

            # Apply Gaussian Blur
            blurred_mouth = cv2.GaussianBlur(
                mouth_roi,
                (31, 31),  # blur strength (must be odd)
                0
            )

            # Put blurred mouth back
            face_color[my:my+mh, mx:mx+mw] = blurred_mouth

            break  # blur only one mouth

    cv2.imshow("Mouth Blurred", frame)

    if cv2.waitKey(1) == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()


