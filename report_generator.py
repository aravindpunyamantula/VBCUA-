import os
import logging
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors

logger = logging.getLogger(__name__)

def generate_pdf_report(evaluation_data: dict, output_path: str, concept_name: str):
    """
    Generates a structured, professional PDF report of the evaluation results.
    Includes the acoustic waveform visualization.
    """
    try:
        # Create output directories if needed
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        
        # Setup document template (0.75-inch margins)
        doc = SimpleDocTemplate(
            output_path,
            pagesize=letter,
            rightMargin=54,
            leftMargin=54,
            topMargin=54,
            bottomMargin=54
        )
        
        styles = getSampleStyleSheet()
        
        # Define clean, professional color palette
        c_primary = colors.HexColor("#1E293B")   # Slate 800
        c_secondary = colors.HexColor("#475569") # Slate 600
        c_border = colors.HexColor("#E2E8F0")    # Slate 200
        c_bg_light = colors.HexColor("#F8FAFC")  # Slate 50
        c_success = colors.HexColor("#15803D")   # Green 700
        c_danger = colors.HexColor("#B91C1C")    # Red 700
        
        # Custom Typography Styles
        style_title = ParagraphStyle(
            name="DocTitle",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=22,
            leading=26,
            textColor=c_primary,
            spaceAfter=6
        )
        
        style_subtitle = ParagraphStyle(
            name="DocSubtitle",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=11,
            leading=14,
            textColor=c_secondary,
            spaceAfter=20
        )
        
        style_h2 = ParagraphStyle(
            name="SectionHeading",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=14,
            leading=18,
            textColor=c_primary,
            spaceBefore=14,
            spaceAfter=8,
            keepWithNext=True
        )
        
        style_body = ParagraphStyle(
            name="BodyTextCustom",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=14,
            textColor=colors.HexColor("#334155")
        )
        
        style_bold = ParagraphStyle(
            name="BoldTextCustom",
            parent=style_body,
            fontName="Helvetica-Bold"
        )
        
        style_transcript = ParagraphStyle(
            name="TranscriptText",
            parent=style_body,
            fontName="Helvetica-Oblique",
            fontSize=9,
            leading=13,
            textColor=colors.HexColor("#475569")
        )
        
        style_metric_lbl = ParagraphStyle(
            name="MetricLbl",
            parent=style_body,
            fontName="Helvetica-Bold",
            fontSize=10,
            textColor=c_secondary
        )
        
        style_metric_val = ParagraphStyle(
            name="MetricVal",
            parent=style_body,
            fontName="Helvetica",
            fontSize=10,
            textColor=c_primary
        )

        story = []
        
        # 1. Header Section
        story.append(Paragraph("Voice-Based Concept Analyzer (VBCUA)", style_title))
        story.append(Paragraph(f"EVALUATION REPORT & Speech Performance Audit  |  Topic: <b>{concept_name}</b>", style_subtitle))
        story.append(Spacer(1, 10))
        
        # 2. Main Executive Summary Card (Score Dashboard Table)
        status_color = c_success if evaluation_data.get("status") == "Strong" else (c_secondary if evaluation_data.get("status") == "Moderate" else c_danger)
        
        summary_data = [
            [
                Paragraph(f"<font size=28 color='{status_color.hexval()}'><b>{evaluation_data['overall_score']}%</b></font><br/>OVERALL SCORE", style_bold),
                Paragraph(f"<b>Comprehension (70%):</b> {evaluation_data.get('comprehension_score', 0)}%<br/>"
                          f"<b>Speech Fluency (30%):</b> {evaluation_data.get('fluency_score', 0)}%<br/>"
                          f"<b>Evaluation Level:</b> <font color='{status_color.hexval()}'><b>{evaluation_data.get('classification', 'Poor')}</b></font>", style_body)
            ]
        ]
        
        summary_table = Table(summary_data, colWidths=[200, 304])
        summary_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), c_bg_light),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('PADDING', (0, 0), (-1, -1), 16),
            ('BOX', (0, 0), (-1, -1), 1, c_border),
            ('LINEAFTER', (0, 0), (0, 0), 1, c_border)
        ]))
        story.append(summary_table)
        story.append(Spacer(1, 15))
        
        # 3. Embedding Waveform Image if exists
        waveform_path = evaluation_data.get("waveform_img") or "temp_waveform.png"
        if os.path.exists(waveform_path):
            try:
                story.append(Paragraph("Acoustic Waveform Analysis", style_h2))
                img = Image(waveform_path, width=480, height=120)
                story.append(img)
                story.append(Spacer(1, 10))
            except Exception as e:
                logger.error(f"Error drawing waveform in PDF: {str(e)}")
        
        # 4. Speech & Fluency Diagnostics Section
        story.append(Paragraph("Fluency & Delivery Metrics", style_h2))
        
        m = evaluation_data.get("metrics", {})
        metrics_data = [
            [
                Paragraph("Audio Duration", style_metric_lbl),
                Paragraph(f"{m.get('duration_seconds', 0.0)} seconds", style_metric_val),
                Paragraph("Words Spoken", style_metric_lbl),
                Paragraph(f"{m.get('words_count', 0)} words", style_metric_val)
            ],
            [
                Paragraph("Speaking Pace", style_metric_lbl),
                Paragraph(f"{m.get('words_per_minute', 0.0)} WPM", style_metric_val),
                Paragraph("Filler Word Ratio", style_metric_lbl),
                Paragraph(f"{m.get('filler_words_ratio', 0.0) * 100:.1f}% ({m.get('filler_words_count', 0)} fillers)", style_metric_val)
            ],
            [
                Paragraph("Pause Frequency", style_metric_lbl),
                Paragraph(f"{m.get('pauses_count', 0)} silent gaps", style_metric_val),
                Paragraph("Pause Time Ratio", style_metric_lbl),
                Paragraph(f"{m.get('pause_ratio', 0.0) * 100:.1f}% of audio", style_metric_val)
            ]
        ]
        
        metrics_table = Table(metrics_data, colWidths=[120, 132, 120, 132])
        metrics_table.setStyle(TableStyle([
            ('GRID', (0, 0), (-1, -1), 0.5, c_border),
            ('BACKGROUND', (0, 0), (-1, -1), colors.white),
            ('PADDING', (0, 0), (-1, -1), 8),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE')
        ]))
        story.append(metrics_table)
        story.append(Spacer(1, 15))
        
        # 5. Semantic Comprehension Analysis (Key Concept Checkoff)
        story.append(Paragraph("Conceptual Coverage Analysis", style_h2))
        
        eval_part = evaluation_data.get("evaluation", {})
        covered = eval_part.get("covered_points", [])
        missing = eval_part.get("missing_points", [])
        
        concept_check_data = []
        for item in covered:
            concept_check_data.append([
                Paragraph("<font color='#15803D'><b>[✓]</b></font>", style_bold),
                Paragraph(f"<b>Covered:</b> {item}", style_body)
            ])
        for item in missing:
            concept_check_data.append([
                Paragraph("<font color='#B91C1C'><b>[✗]</b></font>", style_bold),
                Paragraph(f"<b>Missing/Weak:</b> {item}", style_body)
            ])
            
        if not concept_check_data:
            concept_check_data.append([
                Paragraph("-", style_body),
                Paragraph("No key conceptual points registered.", style_body)
            ])
            
        concept_table = Table(concept_check_data, colWidths=[30, 474])
        concept_table.setStyle(TableStyle([
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ('PADDING', (0, 0), (-1, -1), 4),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6)
        ]))
        story.append(concept_table)
        story.append(Spacer(1, 15))
        
        # 6. Spoken Transcript
        story.append(Paragraph("Spoken Explanation Transcript", style_h2))
        transcript_box = Table([[Paragraph(evaluation_data.get("transcript", "No speech transcribed."), style_transcript)]], colWidths=[504])
        transcript_box.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), c_bg_light),
            ('PADDING', (0, 0), (-1, -1), 10),
            ('BOX', (0, 0), (-1, -1), 0.5, c_border)
        ]))
        story.append(transcript_box)
        story.append(Spacer(1, 15))
        
        # 7. Detailed Recommendations
        story.append(Paragraph("Evaluator Feedback & Recommendations", style_h2))
        
        feedback_paragraphs = []
        
        # Semantic feedback
        sem_feedback = eval_part.get("semantic_feedback", "")
        feedback_paragraphs.append(Paragraph(f"<b>Conceptual Feedback:</b> {sem_feedback}", style_body))
        
        # Fluency feedback
        tips = evaluation_data.get("delivery_tips", [])
        if tips:
            tips_text = " ".join([f"• {t}" for t in tips])
            feedback_paragraphs.append(Paragraph(f"<b>Speech & Delivery Tips:</b><br/>{tips_text}", style_body))
            
        feedback_table = Table([[Paragraph("<br/><br/>".join([p.text for p in feedback_paragraphs]), style_body)]], colWidths=[504])
        feedback_table.setStyle(TableStyle([
            ('PADDING', (0, 0), (-1, -1), 8),
            ('LINELEFT', (0, 0), (0, 0), 3, c_secondary),
            ('BACKGROUND', (0, 0), (-1, -1), c_bg_light)
        ]))
        story.append(feedback_table)

        doc.build(story)
        logger.info(f"PDF Report generated successfully at: {output_path}")
        
    except Exception as e:
        logger.error(f"Error generating PDF report: {str(e)}")
        raise e
