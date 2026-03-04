from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors

# Create PDF
pdf_file = "AI_Breathing_Event_Report.pdf"
doc = SimpleDocTemplate(pdf_file, pagesize=A4,
                        rightMargin=40, leftMargin=40, topMargin=60, bottomMargin=40)

# Styles
styles = getSampleStyleSheet()
title_style = styles['Title']
heading_style = styles['Heading2']
normal_style = styles['Normal']

# Story (content)
story = []

# Title
story.append(Paragraph("AI-Based Breathing Event Detection System", title_style))
story.append(Spacer(1, 20))

# Introduction
story.append(Paragraph("<b>1. Introduction</b>", heading_style))
story.append(Paragraph(
    "Respiratory health monitoring is crucial for early diagnosis and management of conditions "
    "such as sleep apnea, asthma, and chronic obstructive pulmonary disease (COPD). Traditional "
    "manual assessment methods are time-consuming and prone to errors. This project aims to automate "
    "breathing event detection using an AI-based approach, combining signal processing and deep learning techniques.", 
    normal_style))
story.append(Spacer(1, 12))

# Objective
story.append(Paragraph("<b>2. Objective</b>", heading_style))
story.append(Paragraph(
    "The main objective of this project is to develop a robust system that can automatically detect "
    "breathing events from physiological signals with high accuracy, leveraging machine learning and signal processing techniques.", 
    normal_style))
story.append(Spacer(1, 12))

# System Overview
story.append(Paragraph("<b>3. System Overview</b>", heading_style))
system_points = [
    "<b>Signal Preprocessing:</b> Raw physiological signals are cleaned and normalized. Noise reduction techniques are applied to ensure reliable feature extraction.",
    "<b>Bandpass Filtering:</b> Signals are filtered to retain frequency components relevant to breathing events. Typical band: 0.17–0.4 Hz.",
    "<b>Window Segmentation:</b> Continuous signals are divided into fixed-length windows for analysis.",
    "<b>CNN Classification:</b> Convolutional Neural Networks automatically extract features and classify breathing events.",
    "<b>Leave-One-Subject-Out Validation:</b> Ensures generalization across subjects."
]
for point in system_points:
    story.append(Paragraph(f"• {point}", normal_style))
story.append(Spacer(1, 12))

# Methodology
story.append(Paragraph("<b>4. Methodology</b>", heading_style))
method_points = [
    "<b>Data Acquisition:</b> Signals from respiratory sensors are collected from multiple subjects.",
    "<b>Signal Preprocessing:</b> Detrending, normalization, and artifact removal.",
    "<b>Bandpass Filtering:</b> Apply 4th-order Butterworth bandpass filter.",
    "<b>Segmentation:</b> Signals split into overlapping windows (e.g., 30 seconds per window).",
    "<b>Model Training:</b> CNN architecture trained to classify breathing events.",
    "<b>Validation:</b> Leave-one-subject-out cross-validation."
]
for point in method_points:
    story.append(Paragraph(f"• {point}", normal_style))
story.append(Spacer(1, 12))

# Results Table
story.append(Paragraph("<b>5. Results (Example)</b>", heading_style))
data = [
    ["Metric", "Value"],
    ["Accuracy", "92%"],
    ["Precision", "90%"],
    ["Recall", "91%"],
    ["F1-score", "90.5%"]
]
table = Table(data, hAlign='LEFT', colWidths=[120, 100])
table.setStyle(TableStyle([
    ('BACKGROUND', (0, 0), (-1, 0), colors.lightblue),
    ('TEXTCOLOR', (0, 0), (-1, 0), colors.black),
    ('GRID', (0, 0), (-1, -1), 1, colors.black),
    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
]))
story.append(table)
story.append(Spacer(1, 12))

# Conclusion
story.append(Paragraph("<b>6. Conclusion</b>", heading_style))
story.append(Paragraph(
    "The AI-based breathing event detection system provides a reliable and automated way to monitor "
    "respiratory activity. Using signal preprocessing, bandpass filtering, segmentation, and CNN classification, "
    "it can accurately detect breathing events across multiple subjects, enabling applications in healthcare monitoring and early disease detection.", 
    normal_style))
story.append(Spacer(1, 12))

# Future Work
story.append(Paragraph("<b>7. Future Work</b>", heading_style))
future_points = [
    "Integration with wearable devices for real-time monitoring.",
    "Expanding dataset to include more diverse populations.",
    "Exploring other deep learning architectures such as LSTMs or Transformers for time-series analysis."
]
for point in future_points:
    story.append(Paragraph(f"• {point}", normal_style))

# Build PDF
doc.build(story)

print(f"PDF generated successfully: {pdf_file}")