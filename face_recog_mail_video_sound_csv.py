import cv2
import urllib.request
import numpy as np
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase
from email import encoders
import os
import pygame  # Import pygame for sound handling

# Initialize pygame mixer for sound
pygame.mixer.init()

# Load the buzzer sound (make sure 'buzzer.mp3' is in the same directory as your script)
buzzer_sound = pygame.mixer.Sound('buzzer.mp3')  # Replace with your file path if needed

# Initialize the OpenCV face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Initialize the OpenCV face recognizer
recognizer = cv2.face.LBPHFaceRecognizer_create()

# Define the dataset folder path
dataset_folder = 'dataset'

# Prepare the training data
faces = []
labels = []
person_names = []

# Loop through all files in the 'dataset' folder
for filename in os.listdir(dataset_folder):
    img_path = os.path.join(dataset_folder, filename)
    
    # Check if the file is an image (you can add more checks if needed)
    if filename.endswith(".jpg") or filename.endswith(".png"):
        image = cv2.imread(img_path)
        if image is None:
            print(f"Error loading image: {img_path}")
            continue
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        detected_faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        for (x, y, w, h) in detected_faces:
            face = gray[y:y+h, x:x+w]
            faces.append(face)
            labels.append(len(faces) - 1)  # Assigning a unique label for each face
            person_names.append(filename.split('.')[0])  # Using the filename (without extension) as the name

# Train the recognizer
recognizer.train(faces, np.array(labels))

# Email configuration
SENDER_EMAIL = "1122test7312@gmail.com"  # Replace with your email
SENDER_PASSWORD = "ersl uzgl xbny rjez"  # Replace with your app password
RECEIVER_EMAIL = "revvatsa9@gmail.com"  # Replace with the receiver's email
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587

# Function to send email with a video attachment
def send_email_with_video(subject, body, video_path):
    msg = MIMEMultipart()
    msg['From'] = SENDER_EMAIL
    msg['To'] = RECEIVER_EMAIL
    msg['Subject'] = subject
    msg.attach(MIMEText(body, 'plain'))

    # Attach the video file
    try:
        with open(video_path, 'rb') as f:
            part = MIMEBase('application', 'octet-stream')
            part.set_payload(f.read())
        encoders.encode_base64(part)
        part.add_header('Content-Disposition', f'attachment; filename="{os.path.basename(video_path)}"')
        msg.attach(part)
    except Exception as e:
        print(f"Error attaching video: {e}")
        return

    try:
        server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
        server.starttls()
        server.login(SENDER_EMAIL, SENDER_PASSWORD)
        text = msg.as_string()
        server.sendmail(SENDER_EMAIL, RECEIVER_EMAIL, text)
        server.quit()
        print("Email with video sent successfully.")
    except Exception as e:
        print(f"Failed to send email: {e}")


# Camera stream URL
url = 'http://192.168.137.147/400x296.jpg'
cv2.namedWindow("Live Transmission", cv2.WINDOW_AUTOSIZE)

# Video recording configuration
# Video recording configuration
fourcc = cv2.VideoWriter_fourcc(*'XVID')
output_video = None
video_filename = "unrecognized_faces.avi"
recording = False

# Variable to track unrecognized faces
unrecognized_count = 0

while True:
    # Fetch image from the stream
    img_resp = urllib.request.urlopen(url, timeout=5)  # Set timeout to 5 seconds
    imgnp = np.array(bytearray(img_resp.read()), dtype=np.uint8)
    frame = cv2.imdecode(imgnp, -1)

    # Convert the frame to grayscale
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces in the frame
    faces_in_frame = face_cascade.detectMultiScale(gray_frame, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    for (x, y, w, h) in faces_in_frame:
        face = gray_frame[y:y+h, x:x+w]
        label, confidence = recognizer.predict(face)
        name = "Robber"  # Default to "Robber" if no match is found
        if confidence < 100:
            name = person_names[label]
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, name, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        # Start recording if an unrecognized person is detected
        if name == "Robber":
            unrecognized_count += 1
            print(f"Warning: Unrecognized person detected! Count: {unrecognized_count}")
            if not recording:
                recording = True
                output_video = cv2.VideoWriter(video_filename, fourcc, 20.0, (frame.shape[1], frame.shape[0]))
            if recording:
                output_video.write(frame)
            
            # Play the buzzer sound when an unrecognized person is detected
            buzzer_sound.play()

        # If unrecognized count exceeds 50, stop recording and send video
        if unrecognized_count >= 50:
            if recording:
                output_video.release()
                recording = False
            send_email_with_video(
                "Unrecognized Person Alert",
                f"More than 50 unrecognized persons have been detected. Total: {unrecognized_count}.",
                video_filename
            )
            unrecognized_count = 0  # Reset count

    # Display the video feed
    cv2.imshow("Live Transmission", frame)

    # Exit on pressing 'q'
    key = cv2.waitKey(5)
    if key == ord('q'):
        if recording:
            output_video.release()
        break

cv2.destroyAllWindows()

# Clean up video file
if os.path.exists(video_filename):
    os.remove(video_filename)
