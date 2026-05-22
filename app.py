from flask import Flask, render_template, Response, jsonify, request
import cv2
import mediapipe as mp
import numpy as np
import os
import json
import time
import base64
import threading
from datetime import datetime

app = Flask(__name__)

# ──────────────────────────────────────────────
# GLOBAL STATE
# ──────────────────────────────────────────────

attendance = {}
student_count = 0
last_marked = {}
COOLDOWN = 10

FACES_DB = "faces_db"
MODEL_FILE = "faces_db/model.yml"
NAMES_FILE = "faces_db/names.json"

os.makedirs(FACES_DB, exist_ok=True)

recognizer = cv2.face.LBPHFaceRecognizer_create()

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

known_names = []
model_ready = False

mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_detection
mp_mesh = mp.solutions.face_mesh
mp_draw = mp.solutions.drawing_utils

lock = threading.Lock()

live_history = []

# ──────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────

def load_model():

    global recognizer
    global known_names
    global model_ready

    if os.path.exists(MODEL_FILE) and os.path.exists(NAMES_FILE):

        recognizer.read(MODEL_FILE)

        with open(NAMES_FILE, "r") as f:
            known_names = json.load(f)

        model_ready = True

        print(f"[MODEL] {len(known_names)} étudiants chargés")

    else:

        model_ready = False
        print("[MODEL] Aucun modèle trouvé")


def train_model():

    global recognizer
    global known_names
    global model_ready

    faces = []
    labels = []

    names_map = {}
    idx = 0

    for fname in os.listdir(FACES_DB):

        if not fname.endswith(".jpg"):
            continue

        name = fname.rsplit("_", 1)[0]

        if name not in names_map:
            names_map[name] = idx
            idx += 1

        path = os.path.join(FACES_DB, fname)

        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            continue

        faces.append(img)
        labels.append(names_map[name])

    if len(faces) < 2:

        model_ready = False
        print("[TRAIN] Pas assez d’images")

        return False

    known_names = [None] * len(names_map)

    for name, i in names_map.items():
        known_names[i] = name

    recognizer.train(faces, np.array(labels))

    recognizer.save(MODEL_FILE)

    with open(NAMES_FILE, "w") as f:
        json.dump(known_names, f)

    model_ready = True

    print(f"[TRAIN] OK - {len(known_names)} étudiants")

    return True


def recognize_face(face_img):

    global model_ready

    name = "Inconnu"
    color = (0, 0, 255)

    if not model_ready:
        return name, color

    try:

        face_gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)

        if face_gray.size == 0:
            return name, color

        face_resized = cv2.resize(face_gray, (100, 100))

        label, conf = recognizer.predict(face_resized)

        print("CONF =", conf)

        if conf < 120 and label < len(known_names):

            name = known_names[label]
            color = (0, 255, 100)

    except Exception as e:
        print("ERREUR RECO :", e)

    return name, color


def hand_raised(hand_landmarks, frame_h):

    wrist_y = (
        hand_landmarks.landmark[
            mp_hands.HandLandmark.WRIST
        ].y * frame_h
    )

    return wrist_y < frame_h * 0.45


def is_live_face(frame):

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    laplacian_var = cv2.Laplacian(
        gray,
        cv2.CV_64F
    ).var()

    brightness = np.mean(gray)

    edges = cv2.Canny(gray, 100, 200)

    edge_density = (
        np.sum(edges > 0) /
        (gray.shape[0] * gray.shape[1])
    )

    if laplacian_var < 120:
        return False

    if brightness < 40:
        return False

    if edge_density < 0.015:
        return False

    return True


def overlay_transparent(background, overlay, x, y, w, h):

    if overlay is None:
        return background

    if x < 0 or y < 0:
        return background

    overlay = cv2.resize(overlay, (w, h))

    if overlay.shape[2] < 4:
        return background

    b, g, r, a = cv2.split(overlay)

    mask = cv2.merge((a, a, a))

    overlay_color = cv2.merge((b, g, r))

    roi = background[y:y+h, x:x+w]

    if roi.shape[0] != h or roi.shape[1] != w:
        return background

    alpha = mask.astype(float) / 255
    background_alpha = 1.0 - alpha

    roi = roi.astype(float)
    overlay_color = overlay_color.astype(float)

    blended = (
        alpha * overlay_color
    ) + (
        background_alpha * roi
    )

    background[y:y+h, x:x+w] = blended.astype(np.uint8)

    return background


load_model()

# ──────────────────────────────────────────────
# ATTENDANCE
# ──────────────────────────────────────────────

def gen_attendance():

    global attendance
    global last_marked
    global student_count

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    hands_det = mp_hands.Hands(
        max_num_hands=2,
        min_detection_confidence=0.6
    )

    face_det = mp_face.FaceDetection(
        min_detection_confidence=0.6
    )

    while True:

        ok, frame = cap.read()

        if not ok:
            break

        frame = cv2.flip(frame, 1)

        h, w = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        face_result = face_det.process(rgb)

        detected_names = []

        if face_result.detections:

            student_count = len(face_result.detections)

            for det in face_result.detections:

                bb = det.location_data.relative_bounding_box

                x = max(0, int(bb.xmin * w))
                y = max(0, int(bb.ymin * h))

                bw = int(bb.width * w)
                bh = int(bb.height * h)

                face_img = frame[y:y+bh, x:x+bw]

                name, color = recognize_face(face_img)

                detected_names.append(name)

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x+bw, y+bh),
                    color,
                    2
                )

                cv2.putText(
                    frame,
                    name,
                    (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2
                )

        hand_result = hands_det.process(rgb)

        hand_up = False

        if hand_result.multi_hand_landmarks:

            for hl in hand_result.multi_hand_landmarks:

                if hand_raised(hl, h):
                    hand_up = True

                mp_draw.draw_landmarks(
                    frame,
                    hl,
                    mp_hands.HAND_CONNECTIONS
                )

        live_now = is_live_face(frame)

        live_history.append(live_now)

        if len(live_history) > 10:
            live_history.pop(0)

        live = live_history.count(True) >= 6

        now = time.time()

        if hand_up and live:

            for name in detected_names:

                if name != "Inconnu":

                    if now - last_marked.get(name, 0) > COOLDOWN:

                        with lock:

                            attendance[name] = datetime.now().strftime("%H:%M:%S")

                            last_marked[name] = now

            cv2.putText(
                frame,
                "MAIN LEVEE ✓",
                (10, h-20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0,255,200),
                2
            )

        if not live:

            cv2.putText(
                frame,
                "PHOTO DETECTEE",
                (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,0,255),
                3
            )

        cv2.rectangle(frame, (0,0), (w,40), (15,15,30), -1)

        cv2.putText(
            frame,
            f"Etudiants: {student_count} | Presences: {len(attendance)}",
            (10,28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (200,230,255),
            2
        )

        _, buf = cv2.imencode(".jpg", frame)

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" +
            buf.tobytes() +
            b"\r\n"
        )

    cap.release()

# ──────────────────────────────────────────────
# COUNT
# ──────────────────────────────────────────────

def gen_count():

    global student_count

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    face_det = mp_face.FaceDetection(
        min_detection_confidence=0.6
    )

    while True:

        ok, frame = cap.read()

        if not ok:
            break

        frame = cv2.flip(frame, 1)

        h, w = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        res = face_det.process(rgb)

        count = 0

        if res.detections:

            count = len(res.detections)

            for det in res.detections:

                bb = det.location_data.relative_bounding_box

                x = max(0, int(bb.xmin * w))
                y = max(0, int(bb.ymin * h))

                bw = int(bb.width * w)
                bh = int(bb.height * h)

                face_img = frame[y:y+bh, x:x+bw]

                name, color = recognize_face(face_img)

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x+bw, y+bh),
                    color,
                    2
                )

                cv2.putText(
                    frame,
                    name,
                    (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2
                )

        student_count = count

        cv2.rectangle(frame, (0,0), (w,50), (10,10,25), -1)

        cv2.putText(
            frame,
            f"Etudiants detectes : {count}",
            (10,34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (100,220,255),
            2
        )

        _, buf = cv2.imencode(".jpg", frame)

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" +
            buf.tobytes() +
            b"\r\n"
        )

    cap.release()

# ──────────────────────────────────────────────
# AR
# ──────────────────────────────────────────────

def gen_ar():

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    mesh = mp_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    )

    glasses = cv2.imread(
        "glasses.png",
        cv2.IMREAD_UNCHANGED
    )

    if glasses is None:
        print("ERREUR : glasses.png introuvable")

    while True:

        ok, frame = cap.read()

        if not ok:
            break

        frame = cv2.flip(frame, 1)

        h, w = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        res = mesh.process(rgb)

        if res.multi_face_landmarks:

            lm = res.multi_face_landmarks[0].landmark

            left_eye = lm[33]
            right_eye = lm[263]

            x1 = int(left_eye.x * w)
            y1 = int(left_eye.y * h)

            x2 = int(right_eye.x * w)
            y2 = int(right_eye.y * h)

            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            cy = cy - int((x2 - x1) * 0.15)

            width = int(abs(x2 - x1) * 2.4)
            height = int(width * 0.55)

            x = cx - width // 2
            y = cy - height // 2

            x = max(0, x)
            y = max(0, y)

            frame = overlay_transparent(
                frame,
                glasses,
                x,
                y,
                width,
                height
            )

        cv2.putText(
            frame,
            "AR : Lunettes Virtuelles",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0,255,255),
            2
        )

        _, buf = cv2.imencode(".jpg", frame)

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" +
            buf.tobytes() +
            b"\r\n"
        )

    cap.release()

# ──────────────────────────────────────────────
# LIVENESS
# ──────────────────────────────────────────────

def gen_liveness():

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    hands_det = mp_hands.Hands(
        max_num_hands=2,
        min_detection_confidence=0.6
    )

    face_det = mp_face.FaceDetection(
        min_detection_confidence=0.6
    )

    while True:

        ok, frame = cap.read()

        if not ok:
            break

        frame = cv2.flip(frame, 1)

        h, w = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        face_res = face_det.process(rgb)

        hand_res = hands_det.process(rgb)

        live_now = is_live_face(frame)

        live_history.append(live_now)

        if len(live_history) > 10:
            live_history.pop(0)

        live = live_history.count(True) >= 6

        hand_up = False

        if hand_res.multi_hand_landmarks:

            for hl in hand_res.multi_hand_landmarks:

                if hand_raised(hl, h):
                    hand_up = True

                mp_draw.draw_landmarks(
                    frame,
                    hl,
                    mp_hands.HAND_CONNECTIONS
                )

        if face_res.detections:

            for det in face_res.detections:

                bb = det.location_data.relative_bounding_box

                x = max(0, int(bb.xmin*w))
                y = max(0, int(bb.ymin*h))

                bw = int(bb.width*w)
                bh = int(bb.height*h)

                color = (0,255,100) if live else (0,0,255)

                cv2.rectangle(
                    frame,
                    (x,y),
                    (x+bw,y+bh),
                    color,
                    3
                )

        status = ""
        color_s = (255,255,255)

        if not face_res.detections:

            status = "Aucun visage detecte"
            color_s = (150,150,150)

        elif not live:

            status = "PHOTO DETECTEE"
            color_s = (0,0,255)

        elif not hand_up:

            status = "Levez la main"
            color_s = (0,200,255)

        else:

            status = "PRESENCE HUMAINE CONFIRMEE"
            color_s = (0,255,100)

        cv2.rectangle(frame, (0,h-55), (w,h), (10,10,25), -1)

        cv2.putText(
            frame,
            status,
            (10,h-15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color_s,
            2
        )

        _, buf = cv2.imencode(".jpg", frame)

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" +
            buf.tobytes() +
            b"\r\n"
        )

    cap.release()

# ──────────────────────────────────────────────
# ROUTES
# ──────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/attendance")
def attendance_page():
    return render_template("attendance.html")

@app.route("/count")
def count_page():
    return render_template("count.html")

@app.route("/ar")
def ar_page():
    return render_template("ar.html")

@app.route("/liveness")
def liveness_page():
    return render_template("liveness.html")

@app.route("/register")
def register_page():
    return render_template("register.html")

# ──────────────────────────────────────────────
# VIDEO ROUTES
# ──────────────────────────────────────────────

@app.route("/video/attendance")
def video_attendance():
    return Response(
        gen_attendance(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )

@app.route("/video/count")
def video_count():
    return Response(
        gen_count(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )

@app.route("/video/ar")
def video_ar():
    return Response(
        gen_ar(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )

@app.route("/video/liveness")
def video_liveness():
    return Response(
        gen_liveness(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )

# ──────────────────────────────────────────────
# API
# ──────────────────────────────────────────────

@app.route("/api/attendance")
def api_attendance():

    with lock:
        return jsonify(attendance)

@app.route("/api/reset", methods=["POST"])
def api_reset():

    with lock:

        attendance.clear()
        last_marked.clear()

    return jsonify({"status": "ok"})


@app.route("/api/count")
def api_count():
    return jsonify({"count": student_count})


@app.route("/api/register", methods=["POST"])
def api_register():

    data = request.json

    name = data.get("name", "").strip()
    image = data.get("image", "")

    if not name or not image:

        return jsonify({
            "status":"error",
            "msg":"Nom ou image manquant"
        }), 400

    img_bytes = base64.b64decode(
        image.split(",")[-1]
    )

    arr = np.frombuffer(img_bytes, np.uint8)

    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        1.1,
        5,
        minSize=(60,60)
    )

    if len(faces) == 0:

        return jsonify({
            "status":"error",
            "msg":"Aucun visage detecte"
        }), 400

    saved = 0

    for (x,y,w,h) in faces:

        crop = gray[y:y+h, x:x+w]

        crop = cv2.resize(crop, (100,100))

        lap = cv2.Laplacian(
            crop,
            cv2.CV_64F
        ).var()

        if lap < 80:
            continue

        filename = (
            f"{FACES_DB}/"
            f"{name}_{time.time_ns()}.jpg"
        )

        cv2.imwrite(filename, crop)

        saved += 1

    train_model()

    return jsonify({
        "status":"ok",
        "saved":saved,
        "msg":f"{saved} image(s) enregistree(s)"
    })


@app.route("/api/students")
def api_students():

    names = set()

    for fname in os.listdir(FACES_DB):

        if fname.endswith(".jpg"):

            names.add(
                fname.rsplit("_",1)[0]
            )

    return jsonify(sorted(names))

@app.route("/api/delete_all_students", methods=["POST"])
def delete_all_students():

    deleted = 0

    for fname in os.listdir(FACES_DB):

        path = os.path.join(FACES_DB, fname)

        if fname.endswith(".jpg"):
            os.remove(path)
            deleted += 1

    # supprimer modèle
    if os.path.exists(MODEL_FILE):
        os.remove(MODEL_FILE)

    if os.path.exists(NAMES_FILE):
        os.remove(NAMES_FILE)

    global known_names, model_ready

    known_names = []
    model_ready = False

    return jsonify({
        "status":"ok",
        "deleted":deleted
    })

@app.route("/api/delete_student/<name>", methods=["POST"])
def delete_student(name):

    deleted = 0

    for fname in os.listdir(FACES_DB):

        if fname.startswith(name + "_"):

            os.remove(os.path.join(FACES_DB, fname))
            deleted += 1

    # ré-entrainer
    train_model()

    return jsonify({
        "status":"ok",
        "deleted":deleted
    })

# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────

if __name__ == "__main__":

    app.run(
        debug=True,
        port=5000,
        threaded=True
    )