"""Results and mode-notice presentation helpers."""

from __future__ import annotations

import base64
import os


def build_review_mode_notice_html(mode: str) -> str:
    if mode != "review_analysis":
        return ""
    return (
        "<div style='padding:10px;border:1px solid #ddd;border-radius:8px;background:#fff7e6;'>"
        "<b>Review mode</b><br>Reviewing a saved analysis run. "
        "You can inspect other tools/context, but the saved analysis itself stays read-only and is not rerun automatically."
        "</div>"
    )


def build_results_action_html(message: str, file_path: str | None = None) -> str:
    details = message
    if file_path is not None:
        details += f"<br><code>{file_path}</code>"
    return (
        "<div style='padding:10px;border:1px solid #ddd;border-radius:8px;background:#fff;'>"
        f"{details}"
        "</div>"
    )


def build_results_action_unavailable_html(message: str) -> str:
    return build_results_action_html(f"<b>Action not completed</b><br>{message}")


def build_auto_download_payload(file_path: str | None):
    if file_path is None or not os.path.exists(file_path):
        return None
    with open(file_path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("ascii")
    mime_type = "application/pdf" if str(file_path).lower().endswith(".pdf") else "application/octet-stream"
    filename = os.path.basename(file_path)
    file_stamp = int(os.path.getmtime(file_path))
    download_key = f"hyperspectral-download::{filename}::{file_stamp}"
    script = f"""
                        <script>
                        (function() {{
                            const storageKey = {download_key!r};
                            if (window.sessionStorage.getItem(storageKey) === "done") {{
                                return;
                            }}
                            const href = "data:{mime_type};base64,{encoded}";
                            const a = document.createElement('a');
                            a.href = href;
                            a.download = {filename!r};
                            document.body.appendChild(a);
                            a.click();
                            document.body.removeChild(a);
                            window.sessionStorage.setItem(storageKey, "done");
                        }})();
                        </script>
                        """
    return {"script": script, "filename": filename}
