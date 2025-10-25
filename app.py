from flask import Flask, render_template, request, redirect, url_for, send_file, session
import io
import os

# Optional dependencies: import if available, but don't crash if they're missing.
try:
    # transformers (and torch) can be large; try importing only when available
    from transformers import pipeline
    HAS_TRANSFORMERS = True
except Exception:
    pipeline = None
    HAS_TRANSFORMERS = False

try:
    import pdfplumber
    HAS_PDFPLUMBER = True
except Exception:
    pdfplumber = None
    HAS_PDFPLUMBER = False

try:
    import PyPDF2
    HAS_PYPDF2 = True
except Exception:
    PyPDF2 = None
    HAS_PYPDF2 = False

try:
    # optional PDF generator
    from reportlab.pdfgen import canvas
    from reportlab.lib.pagesizes import letter
    HAS_REPORTLAB = True
except Exception:
    HAS_REPORTLAB = False

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'  # specify a folder for temporary PDF storage
app.secret_key = os.environ.get('FLASK_SECRET_KEY', os.urandom(24))

# Ensure upload folder exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Lazy summarizer placeholder. We'll try to create a real summarizer when needed.
summarizer = None

def get_summarizer():
    """Return a callable summarizer(text) -> summary string.

    If transformers is available, instantiate the real model lazily.
    Otherwise return a lightweight fallback summarizer.
    """
    global summarizer
    if summarizer is not None:
        return summarizer

    if HAS_TRANSFORMERS:
        try:
            # initialize the pipeline lazily; this may fail if torch isn't installed
            real = pipeline("summarization", model="facebook/bart-large-cnn")

            def real_summarizer(text):
                if not text:
                    return ""
                # transformers pipeline expects shorter inputs; truncate if very long
                # but let the model handle reasonable sizes
                try:
                    out = real(text, max_length=250, min_length=70, do_sample=False)
                    return out[0]['summary_text']
                except Exception:
                    # fallback to simple heuristic on failure
                    return fallback_summarizer(text)

            summarizer = real_summarizer
            return summarizer
        except Exception:
            # if transformers can't be instantiated, fall back
            pass

    # fallback summarizer: simple heuristic (first N sentences or chars)
    def fallback_summarizer(text):
        if not text:
            return ""
        # split into sentences by simple punctuation heuristic
        sentences = [s.strip() for s in text.replace('\n', ' ').split('.') if s.strip()]
        if len(sentences) == 0:
            # just truncate
            return (text[:500] + '...') if len(text) > 500 else text
        # return first 2-4 sentences depending on length
        take = 2 if len(sentences) >= 2 else 1
        summary = '. '.join(sentences[:take])
        if len(summary) < 200 and len(sentences) > take:
            # add one more sentence when short
            summary = '. '.join(sentences[:min(len(sentences), take+1)])
        return summary + ('.' if not summary.endswith('.') else '')

    summarizer = fallback_summarizer
    return summarizer

@app.route('/', methods=['GET', 'POST'])
def home():
    if request.method == 'POST':
        patient_name = request.form['patient_name']
        doctor_name = request.form['doctor_name']
        date = request.form['date']
        text = request.form.get('text', '')

        # Check if a PDF file is uploaded
        if 'file' in request.files and request.files['file'].filename != '':
            pdf_file = request.files['file']
            pdf_path = os.path.join(app.config['UPLOAD_FOLDER'], pdf_file.filename)
            pdf_file.save(pdf_path)

            # Extract text from PDF using available library
            extracted_text = ''
            if HAS_PDFPLUMBER and pdfplumber is not None:
                try:
                    with pdfplumber.open(pdf_path) as pdf:
                        pages = [p.extract_text() or '' for p in pdf.pages]
                        extracted_text = '\n'.join(pages)
                except Exception:
                    extracted_text = ''
            elif HAS_PYPDF2 and PyPDF2 is not None:
                try:
                    with open(pdf_path, 'rb') as f:
                        reader = PyPDF2.PdfReader(f)
                        pages = [p.extract_text() or '' for p in reader.pages]
                        extracted_text = '\n'.join(pages)
                except Exception:
                    extracted_text = ''
            else:
                # No PDF extraction library available; leave text empty
                extracted_text = ''

            # Use extracted text only if something was found
            if extracted_text:
                text = extracted_text

            # Delete file after attempting extraction
            try:
                os.remove(pdf_path)
            except Exception:
                pass

        # Generate summary if text is provided
        if text:
            # ensure a summarizer callable exists
            summarizer_callable = get_summarizer()
            try:
                summary = summarizer_callable(text)
            except Exception:
                # last-resort: do a simple truncate if something goes wrong
                summary = (text[:500] + '...') if len(text) > 500 else text

            # store last summary in session so download route can access it
            try:
                session['last_summary'] = summary
                session['patient_name'] = patient_name
                session['doctor_name'] = doctor_name
                session['date'] = str(date)
            except Exception:
                # session may fail if cookies disabled; ignore
                pass

            return render_template('summary.html', patient_name=patient_name, doctor_name=doctor_name, date=date, summary=summary)

    return render_template('input_form.html')


@app.route('/download_summary_pdf')
def download_summary_pdf():
    # get summary from session
    summary = session.get('last_summary')
    patient_name = session.get('patient_name', '')
    doctor_name = session.get('doctor_name', '')
    date = session.get('date', '')

    if not summary:
        # nothing to download, redirect back
        return redirect(url_for('home'))

    # If reportlab is available, build a simple PDF in-memory
    if HAS_REPORTLAB:
        buffer = io.BytesIO()
        c = canvas.Canvas(buffer, pagesize=letter)
        width, height = letter
        y = height - 72
        c.setFont('Helvetica-Bold', 14)
        c.drawString(72, y, 'Summary')
        y -= 24
        c.setFont('Helvetica', 10)
        c.drawString(72, y, f'Patient: {patient_name}    Doctor: {doctor_name}    Date: {date}')
        y -= 36
        # draw the summary as wrapped text
        textobj = c.beginText(72, y)
        textobj.setFont('Helvetica', 10)
        for line in summary.split('\n'):
            for wrapped in [line[i:i+90] for i in range(0, len(line), 90)]:
                textobj.textLine(wrapped)
        c.drawText(textobj)
        c.showPage()
        c.save()
        buffer.seek(0)
        return send_file(buffer, as_attachment=True, download_name='summary.pdf', mimetype='application/pdf')

    # fallback: return plain text file
    buffer = io.BytesIO()
    buffer.write(summary.encode('utf-8'))
    buffer.seek(0)
    return send_file(buffer, as_attachment=True, download_name='summary.txt', mimetype='text/plain')

if __name__ == '__main__':
    app.run(debug=True)
