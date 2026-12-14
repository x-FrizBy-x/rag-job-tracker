"""RAG job application copilot."""


def main() -> None:
    import sys

    from jobcopilot.cli import app

    # Windows consoles default to a legacy code page; don't crash on umlauts or arrows.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    app()
