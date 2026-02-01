import cv2
import urllib.request
import numpy as np

# Initialize the OpenCV face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Initialize the OpenCV face recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()

# Load the known images and label them for training
person_images = ["1.jpg", "2.jpg", "3.jpg", "4.jpg"]
person_names = ["Alice", "Bob", "Charlie", "Diana"]

# Prepare the training data
faces = []
labels = []

for img_path, name in zip(person_images, person_names):
    image = cv2.imread(img_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Detect faces in the image
    detected_faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    
    # Assuming each image contains only one face
    for (x, y, w, h) in detected_faces:
        face = gray[y:y+h, x:x+w]
        faces.append(face)
        labels.append(person_names.index(name))

# Train the recognizer
recognizer.train(faces, np.array(labels))

# Camera stream URL
url = 'http://192.168.137.234/320x240.jpg'
cv2.namedWindow("Live Transmission", cv2.WINDOW_AUTOSIZE)

while True:
    # Fetch image from the stream
    img_resp = urllib.request.urlopen(url)
    imgnp = np.array(bytearray(img_resp.read()), dtype=np.uint8)
    frame = cv2.imdecode(imgnp, -1)

    # Convert the frame to grayscale
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces in the frame
    faces_in_frame = face_cascade.detectMultiScale(gray_frame, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    for (x, y, w, h) in faces_in_frame:
        # Extract the face from the frame
        face = gray_frame[y:y+h, x:x+w]

        # Recognize the face
        label, confidence = recognizer.predict(face)
        name = "Robber"  # Default to "Robber" if no match is found

        # If the confidence is below a threshold, we consider the recognition successful
        if confidence < 100:
            name = person_names[label]

        # Draw a rectangle around the face
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Label the face
        cv2.putText(frame, name, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        # Trigger a warning if the person is unrecognized
        if name == "Robber":
            print("Warning: Unrecognized person detected!")

    # Display the video feed
    cv2.imshow("Live Transmission", frame)

    # Exit on pressing 'q'
    key = cv2.waitKey(5)
    if key == ord('q'):
        break

cv2.destroyAllWindows()
