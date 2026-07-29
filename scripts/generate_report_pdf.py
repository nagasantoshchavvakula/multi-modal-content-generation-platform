from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, PageBreak, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
import os

MD_PATH = os.path.join('docs', 'technical_report.md')
PDF_PATH = os.path.join('docs', 'technical_report.pdf')

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name='Justify', alignment=4))


def md_to_paragraphs(md_text):
    lines = md_text.split('\n')
    paras = []
    for line in lines:
        if line.strip() == '':
            paras.append(Spacer(1, 6))
        else:
            paras.append(Paragraph(line.replace('&', '&amp;'), styles['Normal']))
    return paras


def build_pdf():
    with open(MD_PATH, 'r', encoding='utf-8') as f:
        md = f.read()

    doc = SimpleDocTemplate(PDF_PATH, pagesize=A4,
                            rightMargin=40,leftMargin=40,
                            topMargin=60,bottomMargin=40)

    story = []

    # Title page
    story.append(Spacer(1, 40))
    story.append(Paragraph('Multi-Modal Content Generation Platform — Technical Report', styles['Title']))
    story.append(Spacer(1, 12))
    story.append(Paragraph('Student: Nagasantosh Chandrashekar Chavvakula', styles['Normal']))
    story.append(Paragraph('Submission Date: 29-July-2026', styles['Normal']))
    story.append(PageBreak())

    # Convert markdown body to paragraphs (simple)
    paras = md_to_paragraphs(md)
    story.extend(paras)

    doc.build(story)
    print('PDF written to', PDF_PATH)


if __name__ == '__main__':
    build_pdf()
