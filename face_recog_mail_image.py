import cv2
import urllib.request
import numpy as np
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.image import MIMEImage
import io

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
    if image is None:
        print(f"Error loading image: {img_path}")
        continue  # Skip this image and continue with the next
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

# Email configuration
SENDER_EMAIL = "1122test7312@gmail.com"  # Replace with your email
SENDER_PASSWORD = "ersl uzgl xbny rjez"  # Replace with your email password or app password
RECEIVER_EMAIL = "revvatsa9@gmail.com"  # Replace with the receiver's email
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587

# Function to send email with an image attachment
def send_email(subject, body, image):
    msg = MIMEMultipart()
    msg['From'] = SENDER_EMAIL
    msg['To'] = RECEIVER_EMAIL
    msg['Subject'] = subject
    msg.attach(MIMEText(body, 'plain'))

    # Attach the image
    img_io = io.BytesIO()  # Create a byte stream to hold the image
    ret, img_encoded = cv2.imencode('.jpg', image)  # Encode the image as JPEG
    if ret:
        img_io.write(img_encoded.tobytes())  # Write the image bytes into the byte stream
        img_io.seek(0)  # Move back to the beginning of the byte stream
        img_attachment = MIMEImage(img_io.read(), name="unrecognized_face.jpg")  # Attach the image
        msg.attach(img_attachment)
    
    try:
        server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
        server.starttls()  # Secure the connection
        server.login(SENDER_EMAIL, SENDER_PASSWORD)
        text = msg.as_string()
        server.sendmail(SENDER_EMAIL, RECEIVER_EMAIL, text)
        server.quit()
        print("Email sent successfully.")
    except Exception as e:
        print(f"Failed to send email: {e}")

# Camera stream URL
url = 'http://192.168.137.47/320x240.jpg'
cv2.namedWindow("Live Transmission", cv2.WINDOW_AUTOSIZE)

# Variable to track unrecognized faces
unrecognized_count = 0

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
            unrecognized_count += 1
            print("Warning: Unrecognized person detected!")
        
        # If unrecognized count exceeds 20, send an email with the image attached
        if unrecognized_count > 20:
            send_email("Unrecognized Person Alert", f"More than 20 unrecognized persons have been detected. Total: {unrecognized_count}.", frame)
            unrecognized_count = 0  # Reset count after sending email

    # Display the video feed
    cv2.imshow("Live Transmission", frame)

    # Exit on pressing 'q'
    key = cv2.waitKey(5)
    if key == ord('q'):
        break

cv2.destroyAllWindows()
