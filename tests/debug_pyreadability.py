#!/usr/bin/env python3
from pathlib import Path


def preview(value: object, n: int = 240) -> str:
    s = str(value)
    s = s.replace("\n", "\\n")
    if len(s) > n:
        return s[:n] + "..."
    return s


def main() -> None:
    html_path = Path("data/1/1_https_en_wikipedia_org_wiki_IEEE_Frank_Rosenblatt_Award.html")

    if not html_path.exists():
        raise FileNotFoundError(f"HTML file not found: {html_path}")

    html = html_path.read_text(encoding="utf-8", errors="ignore")
    print(f"html_path={html_path}")
    print(f"html_chars={len(html)}")

    try:
        import pyreadability
    except Exception as exc:
        print(f"import pyreadability failed: {exc}")
        raise

    print(f"pyreadability_module={pyreadability.__name__}")
    print(f"pyreadability_file={getattr(pyreadability, '__file__', '<unknown>')}")
    print(f"module_attrs_count={len(dir(pyreadability))}")

    top_level_candidates = ("Readability", "parse", "extract", "extract_text")
    for name in top_level_candidates:
        obj = getattr(pyreadability, name, None)
        print(f"top_level.{name}: exists={obj is not None} callable={callable(obj)} type={type(obj).__name__ if obj is not None else 'None'}")

    readability_cls = getattr(pyreadability, "Readability", None)
    if readability_cls is None:
        print("No pyreadability.Readability class found.")
        return

    print("\nConstructing Readability object...")
    try:
        doc = readability_cls(html)
    except TypeError:
        doc = readability_cls(content=html)

    print(f"doc_type={type(doc).__name__}")
    print(f"doc_repr={preview(doc)}")

    candidate_names = ("text", "summary", "article", "content", "html", "parse", "extract", "extract_text")
    print("\nInspecting doc methods/properties:")
    for name in candidate_names:
        attr = getattr(doc, name, None)
        if attr is None:
            print(f"doc.{name}: missing")
            continue

        if callable(attr):
            print(f"doc.{name}: callable")
            try:
                out = attr()
                out_type = type(out).__name__
                out_str = str(out)
                print(f"  return_type={out_type} chars={len(out_str)} preview={preview(out_str)}")
            except Exception as exc:
                print(f"  call_error={exc}")
        else:
            out = attr
            out_type = type(out).__name__
            out_str = str(out)
            print(f"doc.{name}: property type={out_type} chars={len(out_str)} preview={preview(out_str)}")

    print("\nInspecting top-level functions:")
    for name in ("parse", "extract", "extract_text"):
        fn = getattr(pyreadability, name, None)
        if not callable(fn):
            print(f"pyreadability.{name}: missing")
            continue
        print(f"pyreadability.{name}: callable")
        try:
            out = fn(html)
            out_type = type(out).__name__
            out_str = str(out)
            print(f"  return_type={out_type} chars={len(out_str)} preview={preview(out_str)}")
        except Exception as exc:
            print(f"  call_error={exc}")


if __name__ == "__main__":
    main()
