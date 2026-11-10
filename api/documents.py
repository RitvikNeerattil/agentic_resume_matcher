"""Extract text in memory; never write resume files to disk."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile, BadZipFile
from .settings import MAX_TEXT, MAX_UPLOAD


def extract_resume(filename, content):
    if not content or len(content) > MAX_UPLOAD:
        raise ValueError('Choose a nonempty resume smaller than 3 MB.')
    extension = Path(filename).suffix.lower()
    try:
        if extension == '.txt':
            text = content.decode('utf-8-sig')
        elif extension == '.pdf':
            from pypdf import PdfReader
            if not content.startswith(b'%PDF-'):
                raise ValueError('This file is not a valid PDF.')
            reader = PdfReader(BytesIO(content))
            if reader.is_encrypted:
                raise ValueError('Use a PDF without password protection.')
            if len(reader.pages) > 12:
                raise ValueError('Resumes may have at most 12 pages.')
            parts = []
            for page in reader.pages:
                # Avoid decompressing arbitrarily large content streams.
                stream = page.get_contents()
                if stream and len(stream.get_data()) > 5 * 1024 * 1024:
                    raise ValueError('The PDF is too complex. Export a simpler PDF or TXT.')
                parts.append(page.extract_text() or '')
            text = '\n'.join(parts)
        elif extension == '.docx':
            from docx import Document
            with ZipFile(BytesIO(content)) as archive:
                if sum(info.file_size for info in archive.infolist()) > 15 * 1024 * 1024:
                    raise ValueError('The document expands beyond the supported size.')
            doc = Document(BytesIO(content))
            text = '\n'.join([p.text for p in doc.paragraphs] +
                             [cell.text for table in doc.tables for row in table.rows for cell in row.cells])
        else:
            raise ValueError('Upload a PDF, DOCX or UTF-8 TXT resume.')
    except (ValueError, UnicodeDecodeError, BadZipFile) as exc:
        if isinstance(exc, ValueError) and not isinstance(exc, UnicodeDecodeError):
            raise
        raise ValueError('The file could not be read. Try exporting it as TXT or PDF.') from None
    except Exception:
        raise ValueError('The file could not be read. Try exporting it as TXT or PDF.') from None
    text = text.replace('\x00', '').strip()
    if len(text) < 80:
        raise ValueError('Not enough readable resume text. Scanned PDFs need OCR first; try DOCX or TXT.')
    if len(text) > MAX_TEXT:
        raise ValueError('Resume text exceeds 30,000 characters. Please shorten the document.')
    return text
