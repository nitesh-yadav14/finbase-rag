"""PDF -> cleaned, section-aware, de-duplicated chunks."""
import re
from pathlib import Path
from pypdf import PdfReader

HEAD = re.compile(r"^(Section [\w-]+:.*|Q\d{3}:.*|\d\.\d .*)$")
NOISE = re.compile(r"^.?\s*(Switch Route|Reconciliation code|Verification reference|Dispute turnaround|Instrument Category|"
                   r"Risk-o-meter|Tax implication|Tier Scope|Billing Engine|Customer notification: Comm|Dispute window)")
IDS = re.compile(r"Q\d{3}:|\([^()]*(query|case)\s*\d+\)|\[Reference[^\]]*\]|\b[A-Z]{2,}(-[A-Z]+)*-\d+\b|"
                 r"Section [\w-]+:|(Guideline|Protocol|Rule|Standards?) [\d.]+")

def clean(text):
    text = text.replace("\u25a0", "₹").replace("\x7f", "•").replace("**", "")
    return re.sub(r"\[Reference[^\]]*\]\.?", "", text, flags=re.S)

def split_long(body, size=1200, overlap=2):
    buf, out = [], []
    for line in body:
        if buf and sum(map(len, buf)) + len(line) > size:
            out.append("\n".join(buf))
            buf = buf[-overlap:]
        buf.append(line)
    return out + (["\n".join(buf)] if buf else [])

def load_chunks(data_dir="data"):
    chunks, seen = [], set()
    for pdf in sorted(Path(data_dir).glob("*.pdf")):
        pages = [p.extract_text() or "" for p in PdfReader(pdf).pages]
        title = pages[0].strip().split("\n")[0]
        lines = clean("\n".join(pages)).split("\n")
        lines = [l.strip() for l in lines if l.strip() and not NOISE.match(l.strip()) and "](#section" not in l]
        sections, head, body = [], "Overview", []
        for line in lines:
            if HEAD.match(line):
                sections.append((head, body))
                head, body = line, []
            else:
                body.append(line)
        sections.append((head, body))
        for head, body in sections:
            for part in split_long(body):
                key = re.sub(r"\W", "", IDS.sub("", head + part)).lower()
                if key in seen:
                    continue
                seen.add(key)
                chunks.append({"doc": title, "file": pdf.name, "section": head[:110], "text": f"{head}\n{part}"})
    return chunks
