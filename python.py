import cv2
import numpy as np

# بارگذاری مدل Haar Cascade برای تشخیص چهره
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# بررسی اینکه مدل به درستی بارگذاری شده باشد
if face_cascade.empty():
    print("خطا: مدل Haar Cascade بارگذاری نشد!")
    exit()

# باز کردن وب‌کم
video_capture = cv2.VideoCapture(0)

while True:
    # گرفتن فریم از وب‌کم
    ret, frame = video_capture.read()
    if not ret:
        print("خطا: نمی‌توان فریم را از وب‌کم خواند!")
        break

    # تبدیل فریم به خاکستری (برای بهبود عملکرد Haar Cascade)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # تشخیص چهره‌ها
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    # رسم کادر دور چهره‌ها
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

    # نمایش فریم
    cv2.imshow('Video', frame)

    # خروج با کلید 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# آزادسازی وب‌کم و بستن پنجره‌ها
video_capture.release()
cv2.destroyAllWindows()