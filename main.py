from deepface import DeepFace
import cv2

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) # 0 tuh webcam utama

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    try:
        result = DeepFace.analyze(
            frame, 
            actions=['emotion'], 
            enforce_detection=False,
            detector_backend='opencv',
            silent=True
        )

        emotion = result[0]['dominant_emotion']
        confidence = result[0]['emotion'][emotion]
        x = result[0]['region']['x']
        y = result[0]['region']['y']
        w = result[0]['region']['w']
        h = result[0]['region']['h']

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, f"{emotion} ({confidence:.1f}%)", 
                    (x, y-10), cv2.FONT_HERSHEY_DUPLEX, 1, (0, 255, 0), 2)

    except Exception as e:
        # pass
        # print("Wajah tidak terdeteksi")
        print(e)

    cv2.imshow("Real-time Ekspresi Wajah - Pre-trained (Tekan Q untuk keluar)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()