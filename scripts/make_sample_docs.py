"""Generate a small set of fictional council PDFs for the demo.

Everything here is made up: the council, the people and the figures.
Run:  python scripts/make_sample_docs.py  (writes to data/pdfs/)
"""
from pathlib import Path

import fitz  # PyMuPDF

OUT = Path(__file__).resolve().parent.parent / "data" / "pdfs"

DOCS = {
    "Full-Council-Minutes-16-March-2026.pdf": """\
MINUTES OF MILLBROOK TOWN COUNCIL MEETING
held on Monday 16th March 2026 at 7.00pm in the Town Hall

Present: Alex Morgan (Chair), Sam Patel, Robin Shaw, Jamie Hart

TC131 Apologies for absence
Taylor Reed had sent apologies.

TC132 Declarations of interest
None received.

TC133 Minutes of the previous meeting
RESOLVED: the minutes of 16th February 2026 were approved as a true record.

TC134 Grant applications
The council considered an application from Millbrook Citizens Advice for
help with running costs of its weekly drop-in session.
RESOLVED: to award a grant of £150 to Millbrook Citizens Advice.

TC135 Market House project
The working group reported that the roof survey is complete. Repair
quotes range from £18,000 to £24,500.
RESOLVED: to seek three formal quotes and report back in May.
ACTION: Clerk to invite tenders by 30th April 2026.

TC136 Safeguarding Policy
RESOLVED: to adopt the Safeguarding Policy 2026 as presented.

TC137 Date of next meeting
Monday 18th May 2026 at 7.00pm.
""",
    "Full-Council-Agenda-18-May-2026.pdf": """\
MILLBROOK TOWN COUNCIL
AGENDA - Full Council, Monday 18th May 2026 at 7.00pm, Town Hall

Item 1 Election of Chair for 2026/27
Item 2 Apologies for absence
Item 3 Declarations of interest
Item 4 Minutes of the meeting held on 16th March 2026
Item 5 Market House project: to consider tenders for roof repairs
Item 6 Play area inspection report
Item 7 Finance: payments list for April 2026
""",
    "Safeguarding-Policy-2026.pdf": """\
Safeguarding Policy 2026

1. Purpose
This policy sets out Millbrook Town Council's commitment to safeguarding
children and adults at risk who come into contact with the council.

2. Scope
This policy applies to all councillors, staff, contractors and volunteers.

3. Designated Safeguarding Lead
The Town Clerk is the Designated Safeguarding Lead. Concerns must be
reported to the Clerk within 24 hours.

4. Training
All staff and councillors complete safeguarding training every two years.

5. Review
This policy will be reviewed every year in March.
""",
    "Budget-and-Precept-2026-27.pdf": """\
MILLBROOK TOWN COUNCIL
Budget and Precept 2026/27

1. Summary
The council set a precept of £96,400 for 2026/27, an increase of 3.5%
on 2025/26.

2. Main budget lines
Staff costs: £48,200
Town Hall running costs: £14,800
Grants to local groups: £4,000
Market House reserve: £12,000
Play areas and open spaces: £9,600

3. Reserves
General reserves are forecast at £41,000 at 31st March 2027.
""",
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, text in DOCS.items():
        doc = fitz.open()
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(50, 50, 545, 800), text, fontsize=10, fontname="helv")
        doc.save(OUT / name)
        doc.close()
        print(f"wrote {OUT / name}")


if __name__ == "__main__":
    main()
