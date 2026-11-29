"""Small builders shared by API-level tests."""

from __future__ import annotations

import json

import fitz


def text_pdf(*pages: str) -> bytes:
    document = fitz.open()
    for text in pages:
        page = document.new_page()
        page.insert_textbox(fitz.Rect(72, 72, 520, 770), text, fontsize=10)
    payload = document.tobytes()
    document.close()
    return payload


def upload(client, session_id: str, payload: bytes, filename: str = "act.pdf"):
    return client.post(
        "/upload_pdf",
        data={"session_id": session_id},
        files=[("files", (filename, payload, "application/pdf"))],
    )


def sse_events(body: str) -> list[tuple[str, dict]]:
    events = []
    for frame in body.replace("\r\n", "\n").split("\n\n"):
        name = None
        data = None
        for line in frame.split("\n"):
            if line.startswith("event:"):
                name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data = line[len("data:") :].strip()
        if name and data is not None:
            events.append((name, json.loads(data)))
    return events
