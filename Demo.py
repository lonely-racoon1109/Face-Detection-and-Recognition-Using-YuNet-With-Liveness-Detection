# Importing necessary packages
import cv2
import mysql.connector
import datetime
import os
import face_recognition
import numpy as np
import pickle
from keras.api.models import load_model
from keras.api.preprocessing.image import img_to_array

# Connect to the database
mydb = mysql.connector.connect(
    host="localhost",
    user="root",
    password=None,  # Replace with your MySQL password if set
    database="face"
)

# Model and encoder path
liveness_model_path = "liveness.keras"
label_encoder_path = "le.pickle"

# Loading Model and Label Encoder
if os.path.exists(liveness_model_path) and os.path.exists(label_encoder_path):
    liveness_model = load_model(liveness_model_path)
    le = pickle.loads(open(label_encoder_path, "rb").read())
else:
    print("Liveness model or label encoder not Found. Skipping liveness detection.")
    liveness_model = None
    le = None

# Detect Liveness Function
def detect_liveness(face_roi):
    if liveness_model is None or le is None:
        return 
    try:
        face = cv2.resize(face_roi,(32,32))
        face = face.astype("float32")/255.0
        face = img_to_array(face)
        face= np.expand_dims(face,axis=0)
        
        preds = liveness_model.predict(face)[0]
        
        j = np.argmax(preds)
        label = le.classes_[j]
        liveness_score = preds[j]

        if label == "Live":
            return True, label, liveness_score
        else:
            return False, label, liveness_score
        
    except Exception as e:
        print("Error in liveness detection.", e)
        return True, 1.0

# Loading student encodings from database.
def load_student_encodings():
    known_face_encodings = []
    known_face_names = []
    mycursor = mydb.cursor()
    try:
        mycursor.execute("SELECT student_id, student_name, img_path FROM student")
        for row in mycursor:
            id, name, image_path = row
            try:
                image = cv2.imread(image_path)
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                encodings = face_recognition.face_encodings(image)
                if encodings:
                    encoding = encodings[0]
                    known_face_encodings.append(encoding)
                    known_face_names.append((id, name))
                else:
                    print(f"No face found in {image_path}")
                    continue
            except Exception as e:
                print(f"Error loading image {image_path}: {e}")
                continue
    except Exception as e:
        print(f"Error loading student data: {e}")
        
    return known_face_encodings, known_face_names

# Assigning facial encodings and face names to load_student_encodings() function
known_face_encodings, known_face_names = load_student_encodings()

# Face detection function
def detect_faces(video_frame, face_detect):
    h,w,_ = video_frame.shape
    face_detect.setInputSize((w,h))
    _, faces = face_detect.detect(video_frame)
    return faces

# face recognization function
def recognize_faces(video_frame, faces, marked_students):
    if faces is None:
        print("No faces")
        return

    for face in faces:
        box = list(map(int, face[:4]))
        x,y,w,h = box
        face_roi = video_frame[y:y + h, x:x + w]
        try:
            face_roi = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
        except Exception as e:
            continue
 
        if face_roi.shape != (face_roi.shape[0], face_roi.shape[1], 3) or face_roi.size == 0:
            print("Invlaid or empty face ROI. Skipping this face.")
            continue


        is_live ,label, liveness_score = detect_liveness(face_roi)

        label = "{}: {:.2f}".format(label,liveness_score)
        try:
            encoding = face_recognition.face_encodings(face_roi)[0]
        except IndexError:
            continue

        matches = face_recognition.compare_faces(known_face_encodings, encoding)
        face_distances = face_recognition.face_distance(known_face_encodings, encoding)
        best_match_index = np.argmin(face_distances)

        if matches[best_match_index]:
            id, name = known_face_names[best_match_index]

            if is_live:  # Liveness check
                cv2.rectangle(video_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(video_frame, f"Student Name : {name}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                cv2.putText(video_frame, label, (x, y - 30), cv2.FONT_HERSHEY_DUPLEX, 0.5, (0, 255, 0), 2)
                if liveness_score > 0.9:
                    if id not in marked_students:
                        markattendance(id, name)
                        marked_students.add(id)

            else:
                cv2.rectangle(video_frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
                cv2.putText(video_frame, f"Student Name : {name}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                cv2.putText(video_frame, label, (x, y - 30), cv2.FONT_HERSHEY_DUPLEX, 0.5, (0, 0, 255), 2)

        else:
            cv2.rectangle(video_frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
            cv2.putText(video_frame, f"Unknown", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

# Mark attendance in database function
def markattendance(student_id, student_name):
    now = datetime.datetime.now()
    current_date = now.date()
    attendance_time = now.strftime("%H:%M:%S")
    mycursor = mydb.cursor()
    try:
        sql = "INSERT INTO attendance (student_id, student_name, attendance_date, attendance_time) VALUES (%s, %s, %s, %s)"
        val = (student_id, student_name, current_date, attendance_time)
        mycursor.execute(sql, val)
        mydb.commit()
        print(f"Attendance Marked for student {student_name} ({student_id}) on {current_date} at {attendance_time}")
    except Exception as e:
        print("Error marking attendance:", e)
        mydb.rollback()

# Main Fucntion
def main():
    try:
        if not os.path.exists("face_detection_yunet_2023mar.onnx"):
            print("Detection model not found.")
            return

        # Load Detection
        face_detect = cv2.FaceDetectorYN.create(
            model = "face_detection_yunet_2023mar.onnx",
            config = " ",
            input_size=(640,480),
            score_threshold= 0.9,
            nms_threshold=0.3,
            top_k = 11
        )

    except Exception as e:
        print("Error loading Yunet model.")
        return
    
    #start camera
    video_capture = cv2.VideoCapture(0)
    marked_students = set()

    while True:
        ret, video_frame = video_capture.read()
        if not ret:
            break
        
        video_frame = cv2.resize(video_frame, (640,480))  
        faces = detect_faces(video_frame,face_detect)
        recognize_faces(video_frame, faces, marked_students)
        cv2.imshow("Video", video_frame)

        k = cv2.waitKey(1) & 0xFF 
        if k == 27:  # Exit if the 'ESC' key is pressed
            break

    video_capture.release()
    cv2.destroyAllWindows()
    mydb.close()

if __name__ == "__main__":
    main()
