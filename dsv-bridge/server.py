"""DSV bridge: iExam/Daisy transfers for the tentanator backend.

The only component that holds SU credentials (``SU_USERNAME``/``SU_PASSWORD``,
read by dsv-wrapper). It exposes a small internal HTTP API the backend calls;
domain logic (which sitting belongs to which exam, combining reports, cover
validation) stays in the backend.

Reads: Daisy course offerings and sittings, iExam quizzes and reports, Daisy
scans. Files it fetches are written into the shared data dir: iExam reports into
``exams_in_raw/`` (where the backend's Moodle combine looks) and Daisy scans
into ``scans/``.

Writes (grade import, graded-PDF upload) change official records. They only
send files from ``graded_exams/``. Whether a submission may happen at all (every
question graded, front pages valid, the reviewed preview unchanged) is decided
by the backend, which is the only caller.
"""
from __future__ import annotations

import os
import re
from typing import Any, Callable, Dict, List, Optional, Tuple, TypeVar

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from dsv_wrapper import DaisyClient, IExamClient, MemoryCache
from dsv_wrapper.models import Semester
from dsv_wrapper.exceptions import AuthenticationError, DSVWrapperError

DATA = os.environ.get("TENTANATOR_DATA_DIR", "/data")
app = FastAPI(title="tentanator dsv-bridge")
# Shared cookie cache so repeated calls reuse the SSO session instead of
# logging in every request.
_COOKIES = MemoryCache()
T = TypeVar("T")


def _configured() -> bool:
    return bool(os.environ.get("SU_USERNAME") and os.environ.get("SU_PASSWORD"))


def _safe_name(name: str, fallback: str) -> str:
    """Bare file name without path parts or characters unsafe on disk."""
    base = os.path.basename(name.replace("\\", "/")).strip()
    base = re.sub(r"[^\w .,()+-]", "_", base).strip(" .")
    return base or fallback


def _write(sub: str, name: str, content: bytes) -> str:
    folder = os.path.join(DATA, sub)
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, name), "wb") as fh:
        fh.write(content)
    return name


def _call(fn: Callable[[], T]) -> T:
    """Run a dsv-wrapper call, mapping its failures to HTTP errors."""
    if not _configured():
        raise HTTPException(503, "SU_USERNAME/SU_PASSWORD are not configured for dsv-bridge")
    try:
        return fn()
    except AuthenticationError as exc:
        raise HTTPException(502, f"SU login failed: {type(exc).__name__}") from exc
    except (DSVWrapperError, httpx.HTTPError) as exc:
        raise HTTPException(502, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/health")
def health() -> Dict[str, Any]:
    """Liveness, and whether SU credentials are configured."""
    return {"status": "ok", "configured": _configured()}


@app.get("/daisy/courses")
def daisy_courses(semester: str, code: str) -> List[Dict[str, Any]]:
    """Course offerings of a semester (``HT2026``) whose code matches ``code``."""
    def run() -> List[Dict[str, Any]]:
        with DaisyClient(cache_backend=_COOKIES) as daisy:
            courses = daisy.get_courses(Semester.from_label(semester), beteckning=code.strip())
        return [
            {"momenttillf_id": int(c.momenttillf_id), "code": c.beteckning, "name": c.name,
             "semester": c.semester.label if c.semester else semester.upper()}
            for c in courses
        ]
    return _call(run)


@app.get("/daisy/sittings")
def daisy_sittings(momenttillf_id: int) -> List[Dict[str, Any]]:
    """Examination sittings of a Daisy course offering, with their iExam course."""
    def run() -> List[Dict[str, Any]]:
        with DaisyClient(cache_backend=_COOKIES) as daisy:
            return [s.model_dump() for s in daisy.get_exam_sittings(momenttillf_id)]
    return _call(run)


@app.get("/iexam/courses/{course_id}/quizzes")
def iexam_quizzes(course_id: int) -> List[Dict[str, Any]]:
    """Quiz activities of an iExam course."""
    def run() -> List[Dict[str, Any]]:
        with IExamClient(cache_backend=_COOKIES) as iexam:
            return [q.model_dump() for q in iexam.get_course_quizzes(course_id)]
    return _call(run)


class ReportsReq(BaseModel):
    """Which iExam quiz (course-module id) to download reports for."""

    cmid: int


@app.post("/iexam/reports")
def iexam_reports(req: ReportsReq) -> Dict[str, str]:
    """Download a quiz's grades and responses reports into ``exams_in_raw/``."""
    def run() -> Dict[str, str]:
        out: Dict[str, str] = {}
        with IExamClient(cache_backend=_COOKIES) as iexam:
            for mode, key in (("overview", "grades_file"), ("responses", "responses_file")):
                report = iexam.download_quiz_report(req.cmid, mode)
                name = _safe_name(report.filename, f"quiz-{req.cmid}-{mode}.xlsx")
                out[key] = _write("exams_in_raw", name, report.content)
        return out
    return _call(run)


class ScanReq(BaseModel):
    """Which Daisy sitting's scan to download, and the file name to save it as."""

    examtillf_id: int
    momenttillf_id: int
    filename: str


@app.post("/daisy/scan")
def daisy_scan(req: ScanReq) -> Dict[str, str]:
    """Download a sitting's scanned exams PDF (cover pages included) into ``scans/``."""
    name = _safe_name(req.filename, f"daisy-{req.examtillf_id}.pdf")
    if not name.lower().endswith(".pdf"):
        name += ".pdf"

    def run() -> Dict[str, str]:
        with DaisyClient(cache_backend=_COOKIES) as daisy:
            pdf = daisy.download_scanned_exams(req.examtillf_id, req.momenttillf_id)
        return {"filename": _write("scans", name, pdf.content)}
    return _call(run)


class SubmitReq(BaseModel):
    """A file under ``graded_exams/`` to send to a Daisy sitting."""

    examtillf_id: int
    momenttillf_id: int
    path: str
    mode: Optional[str] = None
    id_column: str = "PERSONID"


def _submit_file(req: SubmitReq, suffix: str) -> Tuple[str, bytes]:
    """The file to send, refusing any path outside ``graded_exams/``."""
    root = os.path.realpath(os.path.join(DATA, "graded_exams"))
    path = os.path.realpath(os.path.join(DATA, req.path))
    if os.path.commonpath([root, path]) != root or not path.lower().endswith(suffix):
        raise HTTPException(400, f"refusing to send {req.path!r}")
    if not os.path.isfile(path):
        raise HTTPException(404, f"{req.path} does not exist")
    with open(path, "rb") as fh:
        return os.path.basename(path), fh.read()


@app.post("/daisy/import-grades")
def daisy_import_grades(req: SubmitReq) -> Dict[str, Any]:
    """WRITE: import the grade sheet into the sitting (``importeraBetyg``)."""
    name, xlsx = _submit_file(req, ".xlsx")
    if not req.mode:
        raise HTTPException(400, "an import mode is required")

    def run() -> Dict[str, Any]:
        with DaisyClient(cache_backend=_COOKIES) as daisy:
            r = daisy.import_grades(
                req.examtillf_id, req.momenttillf_id, xlsx, filename=name,
                id_column=req.id_column, mode=req.mode, confirm=True)  # type: ignore[arg-type]
        return r.model_dump()
    return _call(run)


@app.post("/daisy/upload-graded")
def daisy_upload_graded(req: SubmitReq) -> Dict[str, Any]:
    """WRITE: upload the graded exams PDF to the sitting."""
    name, pdf = _submit_file(req, ".pdf")

    def run() -> Dict[str, Any]:
        with DaisyClient(cache_backend=_COOKIES) as daisy:
            r = daisy.upload_graded_exams(
                req.examtillf_id, req.momenttillf_id, pdf, filename=name, confirm=True)
        return r.model_dump()
    return _call(run)
