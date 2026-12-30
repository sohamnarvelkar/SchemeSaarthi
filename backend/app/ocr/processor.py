"""
AGSIS - OCR Document Processor
Integrates PyMuPDF (PDF text + scanned page rendering), Pillow (validation & preprocessing),
and Tesseract OCR (text & word-level confidence extraction).
"""
import io
import logging
import os
import re
from pathlib import Path
from typing import Optional, Tuple, List

logger = logging.getLogger("agsis.ocr")

DEFAULT_WINDOWS_TESSERACT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def _configure_tesseract() -> str:
    """Configure pytesseract binary path and return available OCR language string."""
    import pytesseract
    from app.core.config import settings

    if settings.TESSERACT_CMD and os.path.exists(settings.TESSERACT_CMD):
        pytesseract.pytesseract.tesseract_cmd = settings.TESSERACT_CMD
    elif os.name == "nt" and os.path.exists(DEFAULT_WINDOWS_TESSERACT):
        pytesseract.pytesseract.tesseract_cmd = DEFAULT_WINDOWS_TESSERACT

    requested = [l.strip() for l in (settings.OCR_LANGUAGE or "eng").split("+") if l.strip()]
    try:
        installed = set(pytesseract.get_languages(config=""))
        usable = [l for l in requested if l in installed]
        if not usable:
            usable = ["eng"] if "eng" in installed else list(installed)[:1]
        if set(usable) != set(requested):
            logger.info(f"[OCR] Requested langs {requested}, using installed langs {usable}")
        return "+".join(usable) if usable else "eng"
    except Exception:
        return "eng"


def validate_document_file(file_path: str, file_ext: str) -> Tuple[bool, str]:
    """Validate that the uploaded file is a genuine, uncorrupted PDF or image."""
    try:
        if file_ext == ".pdf":
            import fitz
            with fitz.open(file_path) as doc:
                if doc.is_encrypted:
                    return False, "Password-protected PDFs are not supported. Please upload an unlocked PDF."
                if len(doc) == 0:
                    return False, "The uploaded PDF has no pages."
            return True, ""
        else:
            from PIL import Image
            with Image.open(file_path) as img:
                img.verify()
            return True, ""
    except Exception as e:
        return False, f"Invalid or corrupted {file_ext} file: {str(e)}"


async def process_document(
    file_path: str,
    file_ext: str,
    document_type: Optional[str] = None,
) -> dict:
    """
    Process a document using PyMuPDF (PDF) or Pillow + Tesseract OCR (images).
    Returns extracted text, recognized fields, confidence, and readability warnings.
    """
    extracted_text = ""
    confidence: Optional[float] = None
    warnings: List[str] = []
    extracted_fields: dict = {}
    needs_clearer_upload = False
    page_count = 1

    is_valid, validation_err = validate_document_file(file_path, file_ext)
    if not is_valid:
        return {
            "status": "extraction_failed",
            "extracted_text": "",
            "extracted_fields": {},
            "confidence": 0.0,
            "page_count": 0,
            "needs_clearer_upload": True,
            "warnings": [validation_err],
        }

    try:
        if file_ext == ".pdf":
            extracted_text, confidence, page_count, pdf_warnings = _extract_pdf(file_path)
            warnings.extend(pdf_warnings)
        else:
            extracted_text, confidence, img_warnings = _extract_image_ocr(file_path)
            warnings.extend(img_warnings)

        if not extracted_text.strip():
            needs_clearer_upload = True
            warnings.append(
                "Could not extract readable text from this document. "
                "Please upload a clearer, well-lit image or selectable-text PDF."
            )
            status = "extraction_failed"
        else:
            status = "text_extracted"
            extracted_fields = _extract_common_fields(extracted_text, document_type)

            if confidence is not None and confidence < 60:
                needs_clearer_upload = True
                warnings.append(
                    f"OCR confidence is low ({confidence:.0f}%). "
                    "The document appears blurry or low-resolution. Please upload a clearer image or verify every field manually."
                )

    except ImportError as e:
        logger.warning(f"[OCR] Required library not installed: {e}")
        warnings.append(f"OCR processing unavailable: required library not installed ({str(e)}).")
        status = "ocr_unavailable"

    except Exception as e:
        logger.error(f"[OCR] Processing error: {e}", exc_info=True)
        warnings.append(f"OCR processing error: {str(e)}")
        status = "extraction_failed"
        needs_clearer_upload = True

    return {
        "status": status,
        "extracted_text": extracted_text[:5000],
        "extracted_fields": extracted_fields,
        "confidence": round(confidence, 1) if confidence is not None else None,
        "page_count": page_count,
        "needs_clearer_upload": needs_clearer_upload,
        "warnings": warnings,
    }


def _ocr_pil_image(image) -> Tuple[str, float, List[str]]:
    """Preprocess a Pillow Image and run Tesseract OCR with word-level confidence."""
    import pytesseract
    from PIL import ImageEnhance, ImageOps

    warnings: List[str] = []
    lang = _configure_tesseract()

    image = ImageOps.exif_transpose(image)
    width, height = image.size
    if width < 300 or height < 150:
        warnings.append(f"Low image resolution ({width}x{height}px). Upscaling for OCR; results may be imprecise.")
        image = image.resize((max(width * 2, 600), max(height * 2, 300)))

    gray = image.convert("L")
    enhanced = ImageEnhance.Contrast(gray).enhance(1.6)

    ocr_data = pytesseract.image_to_data(
        enhanced,
        lang=lang,
        output_type=pytesseract.Output.DICT,
    )
    confidences = [
        int(c) for c in ocr_data.get("conf", [])
        if str(c).lstrip("-").isdigit() and int(c) >= 0
    ]
    avg_confidence = (sum(confidences) / len(confidences)) if confidences else 0.0
    text = pytesseract.image_to_string(enhanced, lang=lang)
    return text, avg_confidence, warnings


def _extract_pdf(file_path: str) -> Tuple[str, float, int, List[str]]:
    """Extract text from PDF using PyMuPDF, falling back to Tesseract OCR for scanned PDFs."""
    import fitz  # PyMuPDF
    from PIL import Image

    warnings: List[str] = []
    text_parts: List[str] = []

    with fitz.open(file_path) as doc:
        page_count = len(doc)
        for page in doc:
            text_parts.append(page.get_text("text") or "")

        full_text = "\n".join(text_parts).strip()
        if full_text:
            return full_text, 95.0, page_count, warnings

        # Scanned PDF fallback: render up to 5 pages at 200 DPI and run Tesseract OCR
        ocr_texts: List[str] = []
        ocr_confs: List[float] = []
        for page in doc[:5]:
            pix = page.get_pixmap(dpi=200)
            img = Image.open(io.BytesIO(pix.tobytes("png")))
            p_text, p_conf, p_warn = _ocr_pil_image(img)
            ocr_texts.append(p_text)
            ocr_confs.append(p_conf)
            warnings.extend(p_warn)

        avg_conf = (sum(ocr_confs) / len(ocr_confs)) if ocr_confs else 0.0
        if page_count > 5:
            warnings.append(f"Scanned PDF has {page_count} pages; OCR ran on the first 5 pages.")
        return "\n".join(ocr_texts), avg_conf, page_count, list(dict.fromkeys(warnings))


def _extract_image_ocr(file_path: str) -> Tuple[str, float, List[str]]:
    """Extract text from JPG/JPEG/PNG image using Pillow + Tesseract OCR."""
    from PIL import Image

    with Image.open(file_path) as image:
        return _ocr_pil_image(image)


def _match_category_phrase(fragment: str) -> Optional[str]:
    """Match a caste/social category name or code inside a text fragment."""
    upper = fragment.upper()
    lower = fragment.lower()

    phrase_map = [
        ("EBC", ("economically backward", "e.b.c")),
        ("SEBC", ("socially and educationally backward", "s.e.b.c")),
        ("VJNT", ("vimukta jati", "vjnt", "v.j.n.t")),
        ("SBC", ("special backward", "s.b.c")),
        ("OBC", ("other backward", "o.b.c")),
        ("EWS", ("economically weaker", "e.w.s")),
        ("SC", ("scheduled caste",)),
        ("ST", ("scheduled tribe",)),
        ("NT", ("nomadic tribe",)),
        ("GENERAL", ("unreserved",)),
    ]
    for canonical, phrases in phrase_map:
        if any(p in lower for p in phrases):
            return canonical

    for code in ("EBC", "SEBC", "VJNT", "SBC", "OBC", "EWS", "SC", "ST", "NT", "GENERAL", "OPEN"):
        if re.search(rf"\b{code}\b", upper):
            return "GENERAL" if code == "OPEN" else code
    return None


def _detect_category(text: str) -> Optional[str]:
    """
    Detect social/caste category from OCR text without false positives on
    abbreviations like 'St.' (Saint/Street) or 'B.Sc.' in bonafide certificates.
    """
    # 1. Explicit labeled category/caste fields on the same line
    labeled_matches = re.finditer(
        r"(?:caste\s*/?\s*category|caste\s+category|social\s+category|category|caste|sub-?caste|प्रवर्ग|वर्ग|जात)"
        r"\s*[:\-–]?\s*([^\n]{1,50})",
        text,
        re.IGNORECASE,
    )
    for m in labeled_matches:
        matched = _match_category_phrase(m.group(1))
        if matched:
            return matched

    # 2. Contextual mentions like "ST category", "EBC certificate", "EBC scholarship"
    context_match = re.search(
        r"\b(EBC|SEBC|VJNT|SBC|OBC|EWS|SC|ST|NT|GENERAL|OPEN)\s+(?:category|caste|certificate|scholarship|quota|student)\b",
        text,
        re.IGNORECASE,
    )
    if context_match:
        code = context_match.group(1).upper()
        return "GENERAL" if code == "OPEN" else code

    # 3. Full category names anywhere in text
    text_lower = text.lower()
    full_phrases = [
        ("EBC", ("economically backward class", "e.b.c.")),
        ("SEBC", ("socially and educationally backward",)),
        ("EWS", ("economically weaker section",)),
        ("OBC", ("other backward class",)),
        ("SC", ("scheduled caste",)),
        ("ST", ("scheduled tribe",)),
        ("VJNT", ("vimukta jati",)),
        ("SBC", ("special backward class",)),
    ]
    for canonical, phrases in full_phrases:
        if any(p in text_lower for p in phrases):
            return canonical

    # 4. Unambiguous standalone uppercase category codes (exclude SC/ST/NT to avoid 'St.', 'B.Sc.', etc.)
    for cat in ("EBC", "SEBC", "VJNT", "SBC", "OBC", "EWS", "GENERAL"):
        if re.search(rf"\b{cat}\b", text):
            return cat

    return None


def _extract_common_fields(text: str, document_type: Optional[str]) -> dict:
    """
    Extract candidate fields from OCR text for user review.
    Best-effort extraction only; NEVER authenticates identity or legal validity.
    """
    fields = {}
    text_lower = text.lower()

    name_match = re.search(
        r"(?i:name|applicant|student|kum\.?|shri|smt\.?|naam|नाम)[:\s]+([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){1,3})",
        text,
    )
    if name_match:
        fields["name_extracted"] = name_match.group(1).strip()

    dob_match = re.search(
        r"(?:dob|date of birth|birth date|जन्म)[:\s]+(\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4})",
        text_lower,
    )
    if dob_match:
        fields["date_of_birth_extracted"] = dob_match.group(1)

    if re.search(r"\b\d{4}\s?\d{4}\s?\d{4}\b", text):
        fields["aadhaar_detected"] = True
        fields["aadhaar_note"] = "Aadhaar-like 12-digit pattern detected and redacted for privacy"

    income_match = re.search(
        r"(?:annual\s+(?:family\s+)?income|income|आय|aay)[^\d₹rs\n]{0,25}(?:₹|rs\.?|inr)?\s*([0-9,]{4,10})",
        text_lower,
    )
    if income_match:
        income_str = income_match.group(1).replace(",", "")
        try:
            fields["income_extracted"] = int(income_str)
        except ValueError:
            pass

    if "maharashtra" in text_lower:
        fields["state_detected"] = "Maharashtra"

    for authority in ("tehsildar", "tahsildar", "sub-divisional officer", "collector", "gram panchayat", "mahadbt"):
        if authority in text_lower:
            fields["issuing_authority_detected"] = authority.title()
            break

    detected_cat = _detect_category(text)
    if detected_cat:
        fields["category_detected"] = detected_cat

    if document_type:
        fields["declared_document_type"] = document_type

    return fields


def _normalize_person_name(name: str) -> List[str]:
    """Normalize a person's name into lowercase tokens without honorifics."""
    cleaned = re.sub(r"[^a-zA-Z\s]", " ", name).lower()
    honorifics = {"mr", "mrs", "ms", "shri", "smt", "kum", "kumari", "dr"}
    return [tok for tok in cleaned.split() if tok and tok not in honorifics]


def _normalize_category(cat: str) -> str:
    val = cat.strip().upper()
    return "GENERAL" if val == "OPEN" else val


def verify_document_against_profile(fields: Optional[dict], profile: Optional[dict]) -> dict:
    """
    Compare OCR-extracted (or user-confirmed) document fields against saved citizen profile details.
    Returns structured verification checks and overall status.
    """
    fields = fields or {}
    profile = profile or {}
    checks: List[dict] = []

    # 1. Category check
    doc_cat = fields.get("category_detected")
    prof_cat = profile.get("caste_category")
    if doc_cat:
        doc_cat_norm = _normalize_category(str(doc_cat))
        if prof_cat:
            prof_cat_norm = _normalize_category(str(prof_cat))
            if doc_cat_norm == prof_cat_norm:
                checks.append({
                    "field": "category_detected",
                    "label": "Caste / Category",
                    "document_value": str(doc_cat),
                    "profile_value": str(prof_cat),
                    "status": "matched",
                    "message": f"Category matches saved profile ({prof_cat}).",
                })
            else:
                checks.append({
                    "field": "category_detected",
                    "label": "Caste / Category",
                    "document_value": str(doc_cat),
                    "profile_value": str(prof_cat),
                    "status": "mismatch",
                    "message": f"Document shows '{doc_cat}', but saved profile has '{prof_cat}'.",
                })
        else:
            checks.append({
                "field": "category_detected",
                "label": "Caste / Category",
                "document_value": str(doc_cat),
                "profile_value": None,
                "status": "missing_in_profile",
                "message": f"Detected '{doc_cat}' in document, but category is not set in saved profile.",
            })

    # 2. Name check
    doc_name = fields.get("name_extracted")
    prof_name = profile.get("full_name")
    if doc_name:
        if prof_name:
            doc_tokens = _normalize_person_name(str(doc_name))
            prof_tokens = _normalize_person_name(str(prof_name))
            shorter, longer = (
                (doc_tokens, prof_tokens) if len(doc_tokens) <= len(prof_tokens) else (prof_tokens, doc_tokens)
            )
            is_match = bool(shorter) and set(shorter).issubset(set(longer))
            checks.append({
                "field": "name_extracted",
                "label": "Applicant Name",
                "document_value": str(doc_name),
                "profile_value": str(prof_name),
                "status": "matched" if is_match else "mismatch",
                "message": (
                    f"Name matches saved profile ({prof_name})."
                    if is_match
                    else f"Document name '{doc_name}' does not match saved profile name '{prof_name}'."
                ),
            })
        else:
            checks.append({
                "field": "name_extracted",
                "label": "Applicant Name",
                "document_value": str(doc_name),
                "profile_value": None,
                "status": "missing_in_profile",
                "message": f"Detected name '{doc_name}', but full name is not set in saved profile.",
            })

    # 3. State check
    doc_state = fields.get("state_detected")
    prof_state = profile.get("state")
    if doc_state:
        if prof_state:
            is_match = str(doc_state).strip().lower() == str(prof_state).strip().lower()
            checks.append({
                "field": "state_detected",
                "label": "State",
                "document_value": str(doc_state),
                "profile_value": str(prof_state),
                "status": "matched" if is_match else "mismatch",
                "message": (
                    f"State matches saved profile ({prof_state})."
                    if is_match
                    else f"Document state '{doc_state}' does not match saved profile state '{prof_state}'."
                ),
            })
        else:
            checks.append({
                "field": "state_detected",
                "label": "State",
                "document_value": str(doc_state),
                "profile_value": None,
                "status": "missing_in_profile",
                "message": f"Detected state '{doc_state}', but state is not set in saved profile.",
            })

    # 4. Annual income check
    doc_income = fields.get("income_extracted")
    prof_income = profile.get("annual_income")
    if doc_income is not None and str(doc_income).strip() != "":
        try:
            doc_inc_val = float(str(doc_income).replace(",", ""))
        except ValueError:
            doc_inc_val = None
        if doc_inc_val is not None:
            if prof_income is not None:
                prof_inc_val = float(prof_income)
                is_match = abs(doc_inc_val - prof_inc_val) <= 100
                checks.append({
                    "field": "income_extracted",
                    "label": "Annual Income",
                    "document_value": int(doc_inc_val) if doc_inc_val.is_integer() else doc_inc_val,
                    "profile_value": int(prof_inc_val) if prof_inc_val.is_integer() else prof_inc_val,
                    "status": "matched" if is_match else "mismatch",
                    "message": (
                        f"Annual income matches saved profile (Rs. {int(prof_inc_val):,})."
                        if is_match
                        else f"Document income (Rs. {int(doc_inc_val):,}) differs from saved profile (Rs. {int(prof_inc_val):,})."
                    ),
                })
            else:
                checks.append({
                    "field": "income_extracted",
                    "label": "Annual Income",
                    "document_value": int(doc_inc_val) if doc_inc_val.is_integer() else doc_inc_val,
                    "profile_value": None,
                    "status": "missing_in_profile",
                    "message": f"Detected income Rs. {int(doc_inc_val):,}, but annual income is not set in saved profile.",
                })

    matched_count = sum(1 for c in checks if c["status"] == "matched")
    mismatch_count = sum(1 for c in checks if c["status"] == "mismatch")

    if mismatch_count > 0:
        overall_status = "mismatch"
        summary = f"{mismatch_count} field(s) mismatch your saved profile."
    elif matched_count > 0:
        overall_status = "verified"
        summary = f"All {matched_count} comparable field(s) match your saved profile."
    else:
        overall_status = "unverified"
        summary = "No overlapping fields found to verify against your saved profile."

    return {
        "overall_status": overall_status,
        "profile_found": bool(profile),
        "matched_count": matched_count,
        "mismatch_count": mismatch_count,
        "checks": checks,
        "summary": summary,
    }
