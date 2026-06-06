import cv2
import mediapipe as mp
import pygame
import numpy as np

# ---------------------------
# Initialize Sound
# ---------------------------
pygame.mixer.init()

# Load sounds for 3 octaves (octave 4, 5, 6)
# File naming: C4.wav, Cs4.wav, D4.wav, Ds4.wav ... B6.wav
# Falls back gracefully if a file is missing

WHITE_NOTE_NAMES = ["C", "D", "E", "F", "G", "A", "B"]
BLACK_NOTE_NAMES = ["C#", "D#", "F#", "G#", "A#"]
OCTAVES = [4, 5, 6]

# Map  "C4", "C#4", ... -> pygame.Sound
note_sounds = {}
for oct in OCTAVES:
    for n in WHITE_NOTE_NAMES + BLACK_NOTE_NAMES:
        file_base = n.replace("#", "s")          # C# -> Cs
        path = f"sounds/{file_base}{oct}.wav"
        try:
            note_sounds[f"{n}{oct}"] = pygame.mixer.Sound(path)
        except Exception:
            note_sounds[f"{n}{oct}"] = None      # missing sound — silent

# ---------------------------
# Hand Tracking
# ---------------------------
mp_hands = mp.solutions.hands
hands_model = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

HAND_COLORS = {
    "Left":  (255, 120, 50),
    "Right": (50,  120, 255),
}

# ---------------------------
# Webcam
# ---------------------------
cap = cv2.VideoCapture(0)
WIDTH, HEIGHT = 1280, 720
cap.set(3, WIDTH)
cap.set(4, HEIGHT)

# ---------------------------
# Piano Layout  — 3 octaves
# ---------------------------
# Build ordered list of all keys across 3 octaves
# e.g. [("C",4,False), ("C#",4,True), ("D",4,False), ...]
CHROMATIC_ORDER = ["C","C#","D","D#","E","F","F#","G","G#","A","A#","B"]
WHITE_IN_CHROM  = {"C","D","E","F","G","A","B"}

ALL_KEYS = []   # list of (note_name, octave, is_black)
for oct in OCTAVES:
    for n in CHROMATIC_ORDER:
        ALL_KEYS.append((n, oct, n not in WHITE_IN_CHROM))

WHITE_KEYS_ALL = [(n, o) for n, o, b in ALL_KEYS if not b]   # 21 keys
NUM_WHITE      = len(WHITE_KEYS_ALL)   # 21

PIANO_HEIGHT = 200
PIANO_Y      = HEIGHT - PIANO_HEIGHT

WHITE_W = WIDTH // NUM_WHITE          # ~60px per white key
WHITE_H = PIANO_HEIGHT

BLACK_W = int(WHITE_W * 0.60)
BLACK_H = int(WHITE_H * 0.62)

# Semitone -> fractional offset of black key center within its LEFT white key
# C#  sits between C(0) and D(1)  -> center at C + 0.75*WHITE_W
# D#  sits between D(1) and E(2)  -> center at D + 0.75*WHITE_W
# F#  sits between F(3) and G(4)
# G#  sits between G(4) and A(5)
# A#  sits between A(5) and B(6)
BLACK_LEFT_NOTE = {        # black note -> its left white note name
    "C#": "C",
    "D#": "D",
    "F#": "F",
    "G#": "G",
    "A#": "A",
}
BLACK_OFFSET_FRAC = 0.75   # fraction of white key width from left white key start

def build_key_rects():
    """
    Returns list of dicts:
      { key, x1, y1, x2, y2, is_black }
    where key = "C4", "C#4", etc.
    """
    # Map (note, oct) -> x1 for white keys
    white_x = {}
    for idx, (n, o) in enumerate(WHITE_KEYS_ALL):
        white_x[(n, o)] = idx * WHITE_W

    rects = []

    # White key rects first
    for (n, o), x1 in white_x.items():
        rects.append({
            "key": f"{n}{o}",
            "x1": x1, "y1": PIANO_Y,
            "x2": x1 + WHITE_W, "y2": PIANO_Y + WHITE_H,
            "is_black": False
        })

    # Black key rects
    for oct in OCTAVES:
        for bn, left_n in BLACK_LEFT_NOTE.items():
            left_x = white_x.get((left_n, oct))
            if left_x is None:
                continue
            cx = int(left_x + WHITE_W * BLACK_OFFSET_FRAC)
            x1 = cx - BLACK_W // 2
            x2 = cx + BLACK_W // 2
            rects.append({
                "key": f"{bn}{oct}",
                "x1": x1, "y1": PIANO_Y,
                "x2": x2, "y2": PIANO_Y + BLACK_H,
                "is_black": True
            })

    return rects

KEY_RECTS = build_key_rects()


def get_pressed_key(fx, fy):
    if fy < PIANO_Y:
        return None
    # Black keys first
    for r in KEY_RECTS:
        if r["is_black"] and r["x1"] <= fx <= r["x2"] and r["y1"] <= fy <= r["y2"]:
            return r["key"]
    for r in KEY_RECTS:
        if not r["is_black"] and r["x1"] <= fx <= r["x2"] and r["y1"] <= fy <= r["y2"]:
            return r["key"]
    return None


def draw_piano(frame, active_keys: set):
    overlay = frame.copy()

    # Octave divider colors for white keys
    OCT_TINT = {4: (235,235,235), 5: (245,245,245), 6: (238,240,235)}

    # White keys
    for r in KEY_RECTS:
        if r["is_black"]:
            continue
        oct = int(r["key"][-1])
        color = (0, 220, 0) if r["key"] in active_keys else OCT_TINT[oct]
        cv2.rectangle(overlay, (r["x1"], r["y1"]), (r["x2"], r["y2"]), color, -1)
        cv2.rectangle(overlay, (r["x1"], r["y1"]), (r["x2"], r["y2"]), (40, 40, 40), 1)

        # Note label (just note name, no octave number — saves space)
        note_label = r["key"][:-1]   # strip octave digit
        font_scale = 0.45 if WHITE_W < 65 else 0.55
        lx = r["x1"] + WHITE_W // 2 - 7
        ly = r["y2"] - 14
        cv2.putText(overlay, note_label, (lx, ly),
                    cv2.FONT_HERSHEY_DUPLEX, font_scale,
                    (0, 80, 0) if r["key"] in active_keys else (40, 40, 40),
                    1, cv2.LINE_AA)

    # Octave separator lines on white keys
    for oct in OCTAVES[1:]:   # draw line before octave 5 and 6
        first_white_of_oct = f"C{oct}"
        for r in KEY_RECTS:
            if r["key"] == first_white_of_oct and not r["is_black"]:
                cv2.line(overlay, (r["x1"], PIANO_Y), (r["x1"], PIANO_Y + WHITE_H),
                         (100, 100, 200), 2)
                cv2.putText(overlay, f"Oct {oct}",
                            (r["x1"] + 3, PIANO_Y + 14),
                            cv2.FONT_HERSHEY_DUPLEX, 0.38,
                            (80, 80, 180), 1, cv2.LINE_AA)

    # Black keys
    for r in KEY_RECTS:
        if not r["is_black"]:
            continue
        color = (0, 180, 0) if r["key"] in active_keys else (25, 25, 25)
        cv2.rectangle(overlay, (r["x1"], r["y1"]), (r["x2"], r["y2"]), color, -1)
        cv2.rectangle(overlay, (r["x1"], r["y1"]), (r["x2"], r["y2"]), (80, 80, 80), 1)

        note_label = r["key"][:-1]
        lx = r["x1"] + BLACK_W // 2 - 10
        ly = r["y2"] - 8
        cv2.putText(overlay, note_label, (lx, ly),
                    cv2.FONT_HERSHEY_DUPLEX, 0.32,
                    (210, 255, 210) if r["key"] in active_keys else (170, 170, 170),
                    1, cv2.LINE_AA)

    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)


# ---------------------------
# Main loop
# ---------------------------
last_keys = {"Left": None, "Right": None}

while True:
    success, frame = cap.read()
    if not success:
        break

    frame  = cv2.flip(frame, 1)
    rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands_model.process(rgb)

    hand_pressed = {"Left": None, "Right": None}

    if result.multi_hand_landmarks and result.multi_handedness:
        for hand_lm, hand_info in zip(result.multi_hand_landmarks, result.multi_handedness):

            raw_label = hand_info.classification[0].label
            label = "Right" if raw_label == "Left" else "Left"   # mirror correction

            mp_draw.draw_landmarks(frame, hand_lm, mp_hands.HAND_CONNECTIONS)

            # Index fingertip — landmark 8
            tip = hand_lm.landmark[8]
            fx  = int(tip.x * WIDTH)
            fy  = int(tip.y * HEIGHT)

            dot_color = HAND_COLORS[label]
            cv2.circle(frame, (fx, fy), 13, dot_color, -1)
            cv2.circle(frame, (fx, fy), 13, (255, 255, 255), 2)
            cv2.putText(frame, label[0], (fx + 16, fy - 8),
                        cv2.FONT_HERSHEY_DUPLEX, 0.65, dot_color, 2, cv2.LINE_AA)

            hand_pressed[label] = get_pressed_key(fx, fy)

    active_keys = {k for k in hand_pressed.values() if k is not None}
    draw_piano(frame, active_keys)

    # Sound — fire on new key per hand
    for label in ("Left", "Right"):
        current  = hand_pressed[label]
        previous = last_keys[label]
        if current is not None and current != previous:
            snd = note_sounds.get(current)
            if snd:
                snd.play()
        last_keys[label] = current

    # HUD
    if active_keys:
        cv2.putText(frame, "  +  ".join(sorted(active_keys)),
                    (30, 46), cv2.FONT_HERSHEY_DUPLEX, 1.0,
                    (0, 255, 120), 2, cv2.LINE_AA)

    cv2.imshow("Virtual Piano", frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()