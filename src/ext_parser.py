import os
import mimetypes
from markitdown import MarkItDown
import pymupdf4llm

MAX_FILE_SIZE_BYTES = 64 * 1024 * 1024  # 64 MiB
# Parsed bodies longer than this are omitted (filename-only indexing). Embedding
# runs on CPU at a few chunks/s, so this bounds per-file indexing time (~290
# chunks) and, together with the indexer's flush size, the buffered text size.
MAX_TEXT_CHARS = 512 * 1024

# Reuse the MarkItDown instance to avoid re-initialization overhead
_md_instance = MarkItDown()


def _parse_pdf(filepath):
    """Parse PDF using PyMuPDF4LLM for cleaner reading order."""
    return pymupdf4llm.to_markdown(filepath)


def _parse_markitdown(filepath):
    """Parse using Microsoft's MarkItDown."""
    result = _md_instance.convert(filepath)
    return result.text_content


def _parse_txt(filepath):
    """Parse plain text files."""
    # Using errors="replace" so decoding never crashes for plain text reads
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


# Dictionary mapping extensions to their respective parser functions
PARSERS = {
    ".pdf": _parse_pdf,
    ".docx": _parse_markitdown,
    ".pptx": _parse_markitdown,
    ".xlsx": _parse_markitdown,
    ".xls": _parse_markitdown,
    ".csv": _parse_markitdown,
    ".tsv": _parse_markitdown,
    ".html": _parse_markitdown,
    ".htm": _parse_markitdown,
    ".md": _parse_txt,
    ".txt": _parse_txt,
}


def _is_text_file(filepath):
    """
    Fallback text file type detector.
    Checks mimetypes and uses a heuristic to check for null bytes.
    """
    mime_type, _ = mimetypes.guess_type(filepath)
    if mime_type and mime_type.startswith("text/"):
        return True

    # Probe the first 1 KiB to reject obvious binary files before paying the
    # parsing cost. parse_file skips bodies larger than MAX_FILE_SIZE_BYTES
    # (64 MiB), so the indexer's later full-body NUL scan stays bounded.
    try:
        with open(filepath, "rb") as f:
            chunk = f.read(1024)
            if not chunk:
                return True  # Empty file is considered text
            if b"\x00" in chunk:
                return False
            return True
    except Exception:
        return False


def probe_file(filepath):
    """
    Returns metadata dict (filename, ext) for a valid file, or None.
    """
    if not os.path.exists(filepath) or not os.path.isfile(filepath):
        return None
    filename = os.path.basename(filepath)
    _, ext = os.path.splitext(filename)
    return dict(filename=filename, ext=ext.lower())


def parse_file(filepath):
    """
    Parses a file and extracts its text.
    Refuses to handle files larger than 64 MiB.
    """
    result = probe_file(filepath)
    if result is None:
        return None

    result["text"] = None

    file_size = os.path.getsize(filepath)
    # Skip oversized bodies so parsing and downstream full-body checks stay bounded;
    # the file can still be indexed by filename and other metadata.
    if file_size > MAX_FILE_SIZE_BYTES:
        return result

    # Pass 1: Try dictionary-based parser mapping
    parser_fn = PARSERS.get(result["ext"])
    if parser_fn is not None:
        try:
            result["text"] = parser_fn(filepath)
        except Exception:
            pass

    # Pass 2: Fallback to text file detector
    if result["text"] is None and _is_text_file(filepath):
        try:
            result["text"] = _parse_txt(filepath)
        except Exception:
            pass

    # Oversized parsed bodies are omitted like oversized files.
    if result["text"] is not None and len(result["text"]) > MAX_TEXT_CHARS:
        result["text"] = None

    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Parse files to markdown.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--directory", type=str, help="Directory to parse files from (depth=1)")
    group.add_argument("--file", type=str, help="Single file to parse")
    args = parser.parse_args()

    out_dir = "test"
    os.makedirs(out_dir, exist_ok=True)

    def _process_single_file(filepath):
        filename = os.path.basename(filepath)
        print(f"Parsing: {filename} ...")
        result = parse_file(filepath)
        if result and result["text"]:
            base_name, _ = os.path.splitext(filename)
            out_name = f"{base_name}.md"
            out_path = os.path.join(out_dir, out_name)

            with open(out_path, "w", encoding="utf-8") as f:
                f.write(result["text"])
            print(f"  -> Saved to {out_path}")
        else:
            print(f"  -> Ignored: {filename}")

    if args.directory:
        target_dir = args.directory
        for filename in os.listdir(target_dir):
            filepath = os.path.join(target_dir, filename)
            _process_single_file(filepath)

    elif args.file:
        _process_single_file(args.file)
