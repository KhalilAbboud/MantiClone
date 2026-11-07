import sys
import pymupdf

doc = pymupdf.open(sys.argv[1])
print("pages:", len(doc), "| title:", doc.metadata.get("title"))
for n, page in enumerate(doc, 1):
    print(f"\n=== page {n} | text chars: {len(page.get_text())}")
    for img in page.get_images(full=True):
        rects = [tuple(round(v) for v in r) for r in page.get_image_rects(img[0])]
        print(f"  image xref={img[0]} size={img[2]}x{img[3]} rects={rects}")
    for t in page.find_tables().tables:
        rows = t.extract()
        print(f"  table bbox={tuple(round(v) for v in t.bbox)} rows={len(rows)} first={rows[0]}")
    for b in page.get_text("blocks"):
        txt = " ".join(b[4].split())
        if txt.startswith("FIG-") or txt.startswith(("Code ", "Ticket ", "Reference ")):
            print(f"  block y={round(b[1])}-{round(b[3])}: {txt[:80]}")