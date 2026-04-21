import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import drawing_utils
from mediapipe.tasks.python.vision import drawing_styles
import cv2
import numpy as np
import math

def calculate_ear(landmarks, eye_indices):
    """
    Calculate Eye Aspect Ratio (EAR) for blink detection
    EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
    """
    # Get eye landmark points
    p1 = np.array([landmarks[eye_indices[0]].x, landmarks[eye_indices[0]].y])
    p2 = np.array([landmarks[eye_indices[1]].x, landmarks[eye_indices[1]].y])
    p3 = np.array([landmarks[eye_indices[2]].x, landmarks[eye_indices[2]].y])
    p4 = np.array([landmarks[eye_indices[3]].x, landmarks[eye_indices[3]].y])
    p5 = np.array([landmarks[eye_indices[4]].x, landmarks[eye_indices[4]].y])
    p6 = np.array([landmarks[eye_indices[5]].x, landmarks[eye_indices[5]].y])

    # Calculate distances
    dist_p2_p6 = np.linalg.norm(p2 - p6)
    dist_p3_p5 = np.linalg.norm(p3 - p5)
    dist_p1_p4 = np.linalg.norm(p1 - p4)

    # EAR formula
    ear = (dist_p2_p6 + dist_p3_p5) / (2.0 * dist_p1_p4)
    return ear

def draw_landmarks_on_image(rgb_image, detection_result):
    face_landmarks_list = detection_result.face_landmarks
    annotated_image = np.copy(rgb_image)

    # Loop through the detected faces to visualize.
    for idx in range(len(face_landmarks_list)):
        face_landmarks = face_landmarks_list[idx]

        # Draw the face landmarks.
        drawing_utils.draw_landmarks(
            image=annotated_image,
            landmark_list=face_landmarks,
            connections=vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION,
            landmark_drawing_spec=None,
            connection_drawing_spec=drawing_styles.get_default_face_mesh_tesselation_style())
        drawing_utils.draw_landmarks(
            image=annotated_image,
            landmark_list=face_landmarks,
            connections=vision.FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS,
            landmark_drawing_spec=None,
            connection_drawing_spec=drawing_styles.get_default_face_mesh_contours_style())
        drawing_utils.draw_landmarks(
            image=annotated_image,
            landmark_list=face_landmarks,
            connections=vision.FaceLandmarksConnections.FACE_LANDMARKS_LEFT_IRIS,
            landmark_drawing_spec=None,
            connection_drawing_spec=drawing_styles.get_default_face_mesh_iris_connections_style())
        drawing_utils.draw_landmarks(
            image=annotated_image,
            landmark_list=face_landmarks,
            connections=vision.FaceLandmarksConnections.FACE_LANDMARKS_RIGHT_IRIS,
            landmark_drawing_spec=None,
            connection_drawing_spec=drawing_styles.get_default_face_mesh_iris_connections_style())

    return annotated_image

def main():
    # Initialize MediaPipe Face Landmarker
    base_options = python.BaseOptions(model_asset_path='face_landmarker.task')
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
        num_faces=1
    )
    detector = vision.FaceLandmarker.create_from_options(options)

    # Open webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera")
        return

    # Set camera properties for better performance
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    # Eye landmark indices (MediaPipe Face Landmarker)
    LEFT_EYE_INDICES = [362, 385, 387, 263, 373, 380]  # Left eye contour
    RIGHT_EYE_INDICES = [33, 160, 158, 133, 153, 144]  # Right eye contour
    LEFT_IRIS_INDICES = [468, 469, 470, 471, 472]  # Left iris
    RIGHT_IRIS_INDICES = [473, 474, 475, 476, 477]  # Right iris

    print("Starting real-time gaze tracking...")
    print("Press 'q' to quit")

    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame")
            break

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # Detect face landmarks
        detection_result = detector.detect(image)

        if detection_result.face_landmarks:
            face_landmarks = detection_result.face_landmarks[0]

            # Extract iris centers (average of iris landmarks)
            left_iris_center = np.mean([[face_landmarks[i].x, face_landmarks[i].y] for i in LEFT_IRIS_INDICES], axis=0)
            right_iris_center = np.mean([[face_landmarks[i].x, face_landmarks[i].y] for i in RIGHT_IRIS_INDICES], axis=0)

            # Print iris coordinates every frame
            print(f"Left Iris: ({left_iris_center[0]:.3f}, {left_iris_center[1]:.3f}) | Right Iris: ({right_iris_center[0]:.3f}, {right_iris_center[1]:.3f})")

            # Calculate EAR for blink detection
            left_ear = calculate_ear(face_landmarks, LEFT_EYE_INDICES)
            right_ear = calculate_ear(face_landmarks, RIGHT_EYE_INDICES)
            avg_ear = (left_ear + right_ear) / 2.0

            if avg_ear < 0.2:
                print("BLINK DETECTED!")

            # Draw landmarks on frame
            annotated_frame = draw_landmarks_on_image(rgb_frame, detection_result)

            # Convert back to BGR for display
            display_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_RGB2BGR)

            # Add EAR text
            cv2.putText(display_frame, f"EAR: {avg_ear:.3f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        else:
            display_frame = frame

        # Display the frame
        cv2.imshow('Gaze Tracking', display_frame)

        # Check for quit key
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        frame_count += 1

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()