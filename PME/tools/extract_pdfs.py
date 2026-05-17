from pypdf import PdfReader
import sys

paths = [
    r"c:\Users\CHARVI\Desktop\PME\Pme Ai Tools Academic Performance Master Blueprint.pdf",
    r"c:\Users\CHARVI\Desktop\PME\Pme Ai Tools Academic Performance Master Blueprint (1).pdf"
]

for p in paths:
    try:
        reader = PdfReader(p)
        text = []
        for page in reader.pages:
            text.append(page.extract_text() or "")
        out = "\n\n".join(text)
        out_path = p + ".txt"
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(out)
        print(f"WROTE: {out_path}")
    except Exception as e:
        print(f"ERROR processing {p}: {e}")
        sys.exit(1)
print("DONE")
