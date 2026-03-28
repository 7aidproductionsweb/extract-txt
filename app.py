"""
app.py — Interface Gradio pour l'extracteur de texte video
Deployer sur Hugging Face Spaces via GitHub
"""

import gradio as gr
import tempfile
from pathlib import Path
from video_ocr import extract_text_from_video, export_srt, export_txt


def process_video(video_file, progress=gr.Progress()):
    """Traite la video uploadee et retourne les fichiers .srt et .txt."""
    if video_file is None:
        raise gr.Error("Veuillez uploader une video.")

    video_path = video_file

    def progress_callback(ratio, message):
        progress(ratio, desc=message)

    progress(0, desc="Chargement du modele OCR...")
    results = extract_text_from_video(video_path, progress_callback=progress_callback)

    if not results:
        raise gr.Error("Aucun texte detecte dans la video.")

    # Export dans des fichiers temporaires
    tmp_dir = tempfile.mkdtemp()
    base_name = Path(video_path).stem
    srt_path = str(Path(tmp_dir) / f"{base_name}.srt")
    txt_path = str(Path(tmp_dir) / f"{base_name}.txt")

    export_srt(results, srt_path)
    export_txt(results, txt_path)

    # Preview du texte extrait
    preview_lines = []
    for start_ts, end_ts, text in results:
        from video_ocr import seconds_to_srt_time
        preview_lines.append(f"[{seconds_to_srt_time(start_ts)} -> {seconds_to_srt_time(end_ts)}]")
        preview_lines.append(text)
        preview_lines.append("")
    preview = "\n".join(preview_lines)

    return preview, srt_path, txt_path, f"{len(results)} blocs de texte extraits."


# ──────────────────────────────────────────────
# INTERFACE GRADIO
# ──────────────────────────────────────────────

with gr.Blocks(
    title="Extracteur Texte Video",
    theme=gr.themes.Soft(),
) as app:
    gr.Markdown(
        """
        # Extracteur de texte video
        Uploadez une video contenant du texte (blanc sur fond noir) pour extraire
        le contenu avec timecodes au format .srt et .txt.
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            video_input = gr.Video(label="Video (.mp4)", format="mp4")
            btn = gr.Button("Extraire le texte", variant="primary", size="lg")
            status = gr.Textbox(label="Statut", interactive=False)

        with gr.Column(scale=1):
            preview = gr.Textbox(
                label="Apercu du texte extrait",
                lines=18,
                interactive=False,
                show_copy_button=True,
            )
            with gr.Row():
                srt_file = gr.File(label="Telecharger .srt")
                txt_file = gr.File(label="Telecharger .txt")

    btn.click(
        fn=process_video,
        inputs=[video_input],
        outputs=[preview, srt_file, txt_file, status],
    )

if __name__ == "__main__":
    app.launch()
