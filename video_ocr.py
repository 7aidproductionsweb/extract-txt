"""
video_ocr.py
Extraction de texte depuis une vidéo texte blanc sur fond noir.
Sortie : fichier .srt + fichier .txt avec timecodes
Dépendances : pip install opencv-python-headless easyocr numpy
"""

import cv2
import easyocr
import numpy as np
import sys
from pathlib import Path
from datetime import timedelta

# ──────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────
SAMPLE_EVERY_N_SECONDS = 1      # 1 frame par seconde (ajustable)
SIMILARITY_THRESHOLD   = 0.97   # Skip si la frame est quasi-identique à la précédente
MIN_TEXT_LENGTH        = 3      # Ignorer les OCR trop courts (bruit)
LANGUAGES              = ['fr', 'en']  # Langues à détecter

# ──────────────────────────────────────────────
# UTILITAIRES
# ──────────────────────────────────────────────

def seconds_to_srt_time(s: float) -> str:
    td = timedelta(seconds=s)
    total_seconds = int(td.total_seconds())
    ms = int((s - int(s)) * 1000)
    h, rem = divmod(total_seconds, 3600)
    m, sec = divmod(rem, 60)
    return f"{h:02}:{m:02}:{sec:02},{ms:03}"

def frames_are_similar(f1, f2, threshold=SIMILARITY_THRESHOLD) -> bool:
    if f1 is None:
        return False
    diff = cv2.absdiff(f1, f2)
    score = 1 - (np.sum(diff) / (diff.size * 255))
    return score >= threshold

def preprocess_frame(frame):
    """Optimise le contraste pour OCR texte blanc sur fond noir."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 80, 255, cv2.THRESH_BINARY)
    return binary

# ──────────────────────────────────────────────
# EXTRACTION PRINCIPALE
# ──────────────────────────────────────────────

def extract_text_from_video(video_path: str, progress_callback=None):
    """
    Extrait le texte d'une vidéo.
    progress_callback(ratio, message) est appelé pour suivre la progression (0.0 à 1.0).
    """
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {video_path}")

    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0:
        cap.release()
        raise ValueError("Impossible de lire la vidéo (FPS = 0)")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps
    frame_interval = int(fps * SAMPLE_EVERY_N_SECONDS)

    reader = easyocr.Reader(LANGUAGES, gpu=False, verbose=False)

    results = []        # [(timestamp_start, timestamp_end, text)]
    prev_frame = None
    prev_text  = ""
    block_start = None

    frame_idx = 0
    processed = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval == 0:
            timestamp = frame_idx / fps
            preprocessed = preprocess_frame(frame)

            if progress_callback:
                progress_callback(frame_idx / total_frames,
                                  f"Analyse : {seconds_to_srt_time(timestamp)} / {seconds_to_srt_time(duration)}")

            # Skip si frame similaire à la précédente
            if not frames_are_similar(prev_frame, preprocessed):
                ocr_results = reader.readtext(preprocessed, detail=0)
                text = " ".join(ocr_results).strip()

                if len(text) >= MIN_TEXT_LENGTH:
                    if text != prev_text:
                        if prev_text and block_start is not None:
                            results.append((block_start, timestamp, prev_text))
                        block_start = timestamp
                        prev_text = text
                        processed += 1
                else:
                    if prev_text and block_start is not None:
                        results.append((block_start, timestamp, prev_text))
                        prev_text = ""
                        block_start = None

                prev_frame = preprocessed

        frame_idx += 1

    # Dernier bloc éventuel
    if prev_text and block_start is not None:
        results.append((block_start, duration, prev_text))

    cap.release()
    return results

# ──────────────────────────────────────────────
# EXPORT
# ──────────────────────────────────────────────

def export_srt(results, output_path: str):
    with open(output_path, "w", encoding="utf-8") as f:
        for i, (start, end, text) in enumerate(results, 1):
            f.write(f"{i}\n")
            f.write(f"{seconds_to_srt_time(start)} --> {seconds_to_srt_time(end)}\n")
            f.write(f"{text}\n\n")
    print(f"  📄 SRT  → {output_path}")

def export_txt(results, output_path: str):
    with open(output_path, "w", encoding="utf-8") as f:
        for start, end, text in results:
            f.write(f"[{seconds_to_srt_time(start)} → {seconds_to_srt_time(end)}]\n")
            f.write(f"{text}\n\n")
    print(f"  📄 TXT  → {output_path}")

# ──────────────────────────────────────────────
# MAIN — traite tous les .mp4 du dossier courant
# ──────────────────────────────────────────────

if __name__ == "__main__":
    # Utilisation : python video_ocr.py [fichier.mp4 ...]
    # Sans argument : traite tous les .mp4 du dossier courant
    videos = sys.argv[1:] if len(sys.argv) > 1 else list(Path(".").glob("*.mp4"))

    if not videos:
        print("❌ Aucune vidéo .mp4 trouvée.")
        sys.exit(1)

    for video in videos:
        video = str(video)
        results = extract_text_from_video(video)
        base = Path(video).stem
        export_srt(results, f"{base}.srt")
        export_txt(results, f"{base}.txt")

    print("\n🎉 Traitement terminé.")
