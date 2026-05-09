"""
Simple and robust markdown to PDF converter.
"""

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY

def markdown_to_pdf():
    """Convert markdown to simple, clean PDF."""

    print("Creating PDF from documentation...")

    # Read markdown
    with open('CODEBASE_EXPLANATION.md', 'r', encoding='utf-8') as f:
        content = f.read()

    # Create PDF
    pdf_filename = 'ResNet50_Image_Classifier_Documentation.pdf'
    doc = SimpleDocTemplate(
        pdf_filename,
        pagesize=letter,
        rightMargin=72,
        leftMargin=72,
        topMargin=72,
        bottomMargin=18
    )

    story = []
    styles = getSampleStyleSheet()

    # Define custom styles
    title_style = ParagraphStyle(
        'Title',
        parent=styles['Heading1'],
        fontSize=24,
        textColor=colors.HexColor('#1f77b4'),
        spaceAfter=30,
        alignment=TA_CENTER,
        fontName='Helvetica-Bold'
    )

    heading1_style = ParagraphStyle(
        'Heading1Custom',
        parent=styles['Heading1'],
        fontSize=16,
        textColor=colors.HexColor('#1f77b4'),
        spaceAfter=12,
        spaceBefore=12,
        fontName='Helvetica-Bold'
    )

    heading2_style = ParagraphStyle(
        'Heading2Custom',
        parent=styles['Heading2'],
        fontSize=13,
        textColor=colors.HexColor('#333333'),
        spaceAfter=10,
        spaceBefore=10,
        fontName='Helvetica-Bold'
    )

    body_style = ParagraphStyle(
        'BodyCustom',
        parent=styles['BodyText'],
        fontSize=10,
        alignment=TA_JUSTIFY,
        spaceAfter=8
    )

    # Parse lines
    lines = content.split('\n')
    first_title = True

    for i, line in enumerate(lines):
        stripped = line.strip()

        # Skip empty
        if not stripped:
            story.append(Spacer(1, 0.1*inch))
            continue

        # Title
        if stripped.startswith('# ') and first_title:
            title = stripped.replace('# ', '').strip()
            story.append(Paragraph(title, title_style))
            story.append(Spacer(1, 0.2*inch))
            first_title = False
            continue

        # Heading 1
        if stripped.startswith('## '):
            heading = stripped.replace('## ', '').strip()
            if heading and 'Table of Contents' not in heading:
                story.append(PageBreak())
            story.append(Paragraph(heading, heading1_style))
            story.append(Spacer(1, 0.15*inch))
            continue

        # Heading 2
        if stripped.startswith('### '):
            heading = stripped.replace('### ', '').strip()
            story.append(Paragraph(heading, heading2_style))
            story.append(Spacer(1, 0.1*inch))
            continue

        # Code block
        if stripped.startswith('```'):
            continue

        # Skip code end
        if stripped.endswith('```'):
            story.append(Spacer(1, 0.1*inch))
            continue

        # Bullet points
        if stripped.startswith('-') and stripped[1] == ' ':
            bullet = stripped[2:].strip()
            # Simple formatting
            bullet = bullet.replace('**', '')
            bullet = bullet.replace('`', '')
            story.append(Paragraph(f'• {bullet}', body_style))
            continue

        # Table lines - skip
        if '|' in stripped and '-' in stripped:
            continue

        if stripped.startswith('|') and stripped.endswith('|'):
            continue

        # Regular paragraph
        if stripped and not stripped.startswith('---'):
            # Remove markdown formatting
            text = stripped.replace('**', '')
            text = text.replace('`', '')
            text = text.replace('*', '')
            text = text.replace('[', '').replace(']', '')
            text = text.replace('(', '').replace(')', '')

            if text.strip():
                story.append(Paragraph(text, body_style))

    # Build PDF
    doc.build(story)

    print(f"\n[OK] Success!")
    print(f"[OK] PDF File: {pdf_filename}")
    print(f"[OK] Location: c:\\Users\\Shivam\\Dataset Bais\\{pdf_filename}")
    print(f"\nYou can now open and read the PDF documentation.")

if __name__ == "__main__":
    markdown_to_pdf()
