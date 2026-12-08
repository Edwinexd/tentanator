"""Tentanator Textual TUI.

A terminal client over the Rust backend HTTP API. It contains presentation +
navigation only; grading, sampling, scheme parsing, persistence and LLM calls
all live in the backend. The TUI is an equal of the web client: every task the
web GUI can do is reachable here too.

Run:
    TENTANATOR_API=http://127.0.0.1:8787 python app.py
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from pathlib import Path

from rich.markup import escape

from textual import on, work
from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.screen import ModalScreen, Screen
from textual.timer import Timer
from textual.widgets import (
    Button,
    DataTable,
    DirectoryTree,
    Footer,
    Header,
    Input,
    Label,
    ListItem,
    ListView,
    Select,
    SelectionList,
    Static,
    Switch,
    TextArea,
)
from textual.widgets.selection_list import Selection
from textual.widgets.select import InvalidSelectValueError

from api import APIError, TentanatorAPI

# Event handlers are trivial Textual glue (a button press -> one API call); the
# screen-level docstrings already describe behavior, so per-handler docstrings
# add only noise. GradingScreen tracks the grading cursor across several fields.
# The TUI is one cohesive single-file client, hence the module length.
# pylint: disable=missing-function-docstring,too-many-instance-attributes,too-many-lines

# Presentation helpers -------------------------------------------------------


def row_id(row: Dict[str, str], id_columns: List[str]) -> str:
    """Mirror the backend's row id: ID column values joined by '_'."""
    return "_".join(row.get(c, "") for c in id_columns)


def grade_label(student: Dict[str, Any]) -> str:
    """Final grade for display, noting the raw grade when round_up lifted it."""
    grade = student.get("grade", "") or "-"
    rounded = student.get("rounded_from")
    return f"{grade} (rounded from {rounded})" if rounded else grade


def is_meaningful(text: str) -> bool:
    """Mirror the backend's meaningful-response test (display ordering only)."""
    t = (text or "").strip()
    return t not in ("", "-", "N/A")


def match_question(match: Dict[str, Any], language: Optional[str]) -> str:
    """Pick a GlobalBankMatch's question text for the (detected) language."""
    # Swedish prefers q_se; English (and the default) prefers q_en.
    if language == "se":
        return match.get("q_se") or match.get("q_en") or ""
    return match.get("q_en") or match.get("q_se") or ""


def match_answer(match: Dict[str, Any], language: Optional[str]) -> str:
    """Pick a GlobalBankMatch's sample answer for the (detected) language."""
    # Swedish prefers ans_se; English (and the default) prefers ans_en.
    if language == "se":
        return match.get("ans_se") or match.get("ans_en") or ""
    return match.get("ans_en") or match.get("ans_se") or ""


class TentanatorScreen(Screen):
    """Base screen exposing the shared backend client with a precise type."""

    @property
    def api(self) -> TentanatorAPI:
        return self.app.api  # type: ignore[attr-defined,no-any-return]


# Generic widgets ------------------------------------------------------------


class TextPromptScreen(ModalScreen[Optional[str]]):
    """Modal one-line text prompt; dismisses with the entered value or None."""

    BINDINGS = [("escape", "cancel", "Cancel")]

    def __init__(self, prompt: str, initial: str = "") -> None:
        super().__init__()
        self.prompt = prompt
        self.initial = initial

    def compose(self) -> ComposeResult:
        with Vertical(id="promptbox"):
            yield Label(self.prompt)
            yield Input(value=self.initial, id="promptinput")
            with Horizontal(id="promptactions"):
                yield Button("OK", id="ok", variant="primary")
                yield Button("Cancel", id="cancel")

    def on_mount(self) -> None:
        self.query_one("#promptinput", Input).focus()

    @on(Button.Pressed, "#ok")
    @on(Input.Submitted, "#promptinput")
    def _ok(self) -> None:
        self.dismiss(self.query_one("#promptinput", Input).value)

    @on(Button.Pressed, "#cancel")
    def _cancel(self) -> None:
        self.dismiss(None)

    def action_cancel(self) -> None:
        self.dismiss(None)


class FilePickerScreen(TentanatorScreen):
    """Browse the local filesystem and upload a file into exams/, scans/ or raw."""

    BINDINGS = [("escape", "cancel", "Back")]

    _KIND_LABELS = [
        ("exam / grades file (exams/)", "exams"),
        ("scanned exam PDF (scans/)", "scans"),
        ("raw Moodle export (exams_in_raw/)", "raw"),
    ]

    def __init__(
        self, default_kind: str = "exams", kinds: Optional[List[str]] = None
    ) -> None:
        super().__init__()
        self.default_kind = default_kind
        # When ``kinds`` is given, lock the picker to that single upload target
        # (no kind selector); otherwise offer the full set.
        self.kinds = kinds

    def compose(self) -> ComposeResult:
        yield Header()
        yield Label("Pick a file to upload (Enter on a file)")
        if self.kinds is None:
            with Horizontal(id="fpbar"):
                yield Label("Upload as: ")
                yield Select(
                    self._KIND_LABELS,
                    value=self.default_kind,
                    allow_blank=False,
                    id="fpkind",
                )
        yield DirectoryTree(str(Path.home()), id="fptree")
        yield Footer()

    @on(DirectoryTree.FileSelected)
    async def _selected(self, event: DirectoryTree.FileSelected) -> None:
        if self.kinds is not None:
            kind = self.kinds[0]
        else:
            kind = str(self.query_one("#fpkind", Select).value)
        path = str(event.path)
        self.notify(f"Uploading {Path(path).name}…", timeout=3)
        try:
            res = await self.api.upload_file(kind, path)
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        except OSError as exc:
            self.notify(f"Cannot read file: {exc}", severity="error", timeout=8)
            return
        self.dismiss(res.get("filename"))

    def action_cancel(self) -> None:
        self.dismiss(None)


# Landing & new exam ---------------------------------------------------------


class ExamListScreen(TentanatorScreen):
    """Landing screen: list exams (active or archived), create, import, archive."""

    BINDINGS = [
        ("n", "new_exam", "New exam"),
        ("u", "upload", "Upload file"),
        ("c", "combine_moodle", "Combine Moodle"),
        ("b", "global_bank", "Global bank"),
        ("w", "import_workspace", "Import workspace"),
        ("i", "import_legacy", "Import sessions"),
        ("h", "toggle_archived", "Show archived"),
        ("v", "toggle_archive_one", "Archive/restore"),
        ("r", "refresh", "Refresh"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.show_archived = False

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield Label("Exams", id="title")
        yield ListView(id="exams")
        with Horizontal(id="actions"):
            yield Button("New [n]", id="new", variant="primary")
            yield Button("Upload [u]", id="upload")
            yield Button("Combine Moodle [c]", id="combine")
            yield Button("Global bank [b]", id="globalbank")
            yield Button("Import workspace [w]", id="impworkspace")
            yield Button("Show archived [h]", id="togglearch")
            yield Button("Refresh [r]", id="refresh")
        yield Footer()

    async def on_mount(self) -> None:
        await self.refresh_exams()

    async def refresh_exams(self) -> None:
        self.query_one("#title", Label).update("Archived exams" if self.show_archived else "Exams")
        lv = self.query_one("#exams", ListView)
        await lv.clear()
        try:
            exams = await self.api.list_exams(archived=self.show_archived)
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        if not exams:
            hint = "(no archived exams)" if self.show_archived else "(no exams - press 'n')"
            await lv.append(ListItem(Label(hint)))
            return
        for e in exams:
            course = f"  [{e['course']}]" if e.get("course") else ""
            label = (
                f"{e['name']}{course}  -  {e['exam_file']}  "
                f"({e['num_questions']} q, {e['graded_count']} graded, "
                f"updated {e['last_updated'][:19]})"
            )
            await lv.append(ListItem(Label(label), name=e["name"]))

    def action_new_exam(self) -> None:
        self.app.push_screen(NewExamScreen(), self._after_new)

    def _after_new(self, name: Optional[str]) -> None:
        self.run_worker(self.refresh_exams())
        if name:
            self.app.push_screen(
                GradingScreen(name), lambda _r: self.run_worker(self.refresh_exams())
            )

    def action_upload(self) -> None:
        self.app.push_screen(FilePickerScreen())

    def action_combine_moodle(self) -> None:
        self.app.push_screen(
            CombineMoodleScreen(), lambda _r: self.run_worker(self.refresh_exams())
        )

    def action_global_bank(self) -> None:
        self.app.push_screen(GlobalBankScreen())

    def action_import_workspace(self) -> None:
        self.app.push_screen(
            WorkspaceImportScreen(), lambda _r: self.run_worker(self.refresh_exams())
        )

    async def action_import_legacy(self) -> None:
        """Import loose legacy `.tentanator_sessions/` exams into the new format."""
        try:
            result = await self.api.import_legacy_sessions()
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        imported = result.get("imported_exams", [])
        self.notify(f"Imported {len(imported)} legacy exam(s)")
        await self.refresh_exams()

    async def action_toggle_archived(self) -> None:
        self.show_archived = not self.show_archived
        label = "Show active [h]" if self.show_archived else "Show archived [h]"
        self.query_one("#togglearch", Button).label = label
        await self.refresh_exams()

    async def action_toggle_archive_one(self) -> None:
        """Archive (active view) or unarchive (archived view) the highlighted exam."""
        item = self.query_one("#exams", ListView).highlighted_child
        if item is None or not item.name:
            self.notify("Highlight an exam first", severity="warning")
            return
        name = item.name
        try:
            if self.show_archived:
                await self.api.unarchive_exam(name)
                self.notify(f"Unarchived {name}")
            else:
                await self.api.archive_exam(name)
                self.notify(f"Archived {name}")
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        await self.refresh_exams()

    async def action_refresh(self) -> None:
        await self.refresh_exams()

    @on(Button.Pressed, "#new")
    def _new(self) -> None:
        self.action_new_exam()

    @on(Button.Pressed, "#upload")
    def _upload(self) -> None:
        self.action_upload()

    @on(Button.Pressed, "#combine")
    def _combine(self) -> None:
        self.action_combine_moodle()

    @on(Button.Pressed, "#globalbank")
    def _globalbank(self) -> None:
        self.action_global_bank()

    @on(Button.Pressed, "#impworkspace")
    def _impworkspace(self) -> None:
        self.action_import_workspace()

    @on(Button.Pressed, "#togglearch")
    async def _togglearch(self) -> None:
        await self.action_toggle_archived()

    @on(Button.Pressed, "#refresh")
    async def _refresh(self) -> None:
        await self.refresh_exams()

    @on(ListView.Selected)
    def _open(self, event: ListView.Selected) -> None:
        if event.item is not None and event.item.name:
            self.app.push_screen(
                GradingScreen(event.item.name), lambda _r: self.run_worker(self.refresh_exams())
            )


class WorkspaceImportScreen(TentanatorScreen):
    """Import leftover legacy `workspaces/<name>/` folders as exams."""

    BINDINGS = [("escape", "back", "Back")]

    def compose(self) -> ComposeResult:
        yield Header()
        yield Label("Importable legacy workspaces (Enter to import)", id="title")
        yield ListView(id="workspaces")
        yield Footer()

    async def on_mount(self) -> None:
        lv = self.query_one("#workspaces", ListView)
        await lv.clear()
        try:
            workspaces = await self.api.list_legacy_workspaces()
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        if not workspaces:
            await lv.append(ListItem(Label("(no importable workspaces)")))
            return
        for w in workspaces:
            await lv.append(
                ListItem(Label(f"{w['name']}  ({w.get('exams', 0)} exam(s))"), name=w["name"])
            )

    @on(ListView.Selected)
    async def _import(self, event: ListView.Selected) -> None:
        if event.item is None or not event.item.name:
            return
        name = event.item.name
        try:
            result = await self.api.import_workspace(name)
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        imported = result.get("imported_exams", [])
        self.notify(f"Imported {len(imported)} exam(s) from '{name}'")
        self.dismiss(None)

    def action_back(self) -> None:
        self.dismiss(None)


def sitting_label(s: Dict[str, Any]) -> str:
    """One-line label for a Daisy sitting (``DaisySitting``)."""
    return f"{s.get('title') or s.get('examination') or '?'} (Daisy {s.get('examtillf_id')})"


def dsv_problem(status: Optional[Dict[str, Any]]) -> Optional[str]:
    """Why the iExam/Daisy integration can't be used (``DsvStatus``), or None."""
    if not status:
        return None
    if not status.get("enabled"):
        return "The iExam/Daisy integration is not enabled (DSV_BRIDGE_URL is not set)."
    if not status.get("reachable"):
        return f"The iExam/Daisy bridge is unreachable: {status.get('error') or 'unknown error'}"
    if not status.get("configured"):
        return "The iExam/Daisy bridge has no SU credentials configured."
    return None


class SittingPicker(Vertical):
    """Pick a Daisy course offering (search by course code; current semester
    unless one is given), then one of its iExam sittings (tillfällen).
    Posts ``Picked`` with the course and sitting chosen so far."""

    DEFAULT_CSS = """
    SittingPicker { height: auto; }
    SittingPicker Horizontal { height: auto; }
    SittingPicker #sp-code { width: 24; }
    SittingPicker #sp-semester { width: 22; }
    """

    class Picked(Message):
        """The course/sitting choice changed (``sitting`` None: none chosen yet)."""

        def __init__(self, course: Optional[Dict[str, Any]],
                     sitting: Optional[Dict[str, Any]]) -> None:
            super().__init__()
            self.course = course
            self.sitting = sitting

    def __init__(self, code: str = "", **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.code = code
        self.courses: List[Dict[str, Any]] = []
        self.course: Optional[Dict[str, Any]] = None
        self.sittings: List[Dict[str, Any]] = []

    @property
    def api(self) -> TentanatorAPI:
        return self.app.api  # type: ignore[attr-defined,no-any-return]

    def compose(self) -> ComposeResult:
        with Horizontal():
            yield Input(value=self.code, placeholder="course code, e.g. IDSV", id="sp-code")
            yield Input(placeholder="semester (current)", id="sp-semester")
            yield Button("Find in Daisy", id="sp-find")
        yield Select([], id="sp-course", prompt="Course offering")
        yield Select([], id="sp-sitting", prompt="Sitting (tillfälle)")

    def set_code(self, code: str) -> None:
        """Prefill the course code (e.g. the exam's course)."""
        self.query_one("#sp-code", Input).value = code

    @on(Button.Pressed, "#sp-find")
    @on(Input.Submitted, "#sp-code, #sp-semester")
    async def _find(self, event: Message) -> None:
        event.stop()
        code = self.query_one("#sp-code", Input).value.strip()
        if not code:
            self.notify("Enter the course code", severity="warning")
            return
        self._set_course(None)
        semester = self.query_one("#sp-semester", Input).value.strip() or None
        try:
            self.courses = await self.api.dsv_courses(code, semester)
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=10)
            return
        select = self.query_one("#sp-course", Select)
        select.set_options([(f"{c['code']} {c['name']} ({c['semester']})",
                             str(c["momenttillf_id"])) for c in self.courses])
        if not self.courses:
            self.notify("No course offering with that code in that semester", severity="warning")
        elif len(self.courses) == 1:
            select.value = str(self.courses[0]["momenttillf_id"])  # loads its sittings

    def _set_course(self, course: Optional[Dict[str, Any]]) -> None:
        self.course = course
        self.sittings = []
        self.query_one("#sp-sitting", Select).set_options([])
        self.post_message(self.Picked(course, None))

    @on(Select.Changed, "#sp-course")
    async def _course_chosen(self, event: Select.Changed) -> None:
        event.stop()
        course = next((c for c in self.courses
                       if str(c["momenttillf_id"]) == str(event.value)), None)
        self._set_course(course)
        if not course:
            return
        try:
            sittings = await self.api.dsv_sittings(int(course["momenttillf_id"]))
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=10)
            return
        # Only sittings held in iExam can be fetched and graded here.
        self.sittings = [s for s in sittings if s.get("iexam_course_id")]
        self.query_one("#sp-sitting", Select).set_options(
            [(sitting_label(s), str(s["examtillf_id"])) for s in self.sittings])
        if not self.sittings:
            self.notify("That course offering has no iExam sittings", severity="warning")

    @on(Select.Changed, "#sp-sitting")
    def _sitting_chosen(self, event: Select.Changed) -> None:
        event.stop()
        chosen = next((s for s in self.sittings if str(s["examtillf_id"]) == str(event.value)),
                      None)
        self.post_message(self.Picked(self.course, chosen))


class CombineMoodleScreen(TentanatorScreen):
    """Combine two raw Moodle exports (grades + responses) into one exam file.

    The two files are uploaded as ``raw`` (into ``exams_in_raw/``) via the shared
    file picker; the backend pairs them and writes the compiled file into
    ``exams/`` where it appears in the new-exam picker.
    """

    BINDINGS = [("escape", "back", "Back")]

    def __init__(self) -> None:
        super().__init__()
        self.grades_file: Optional[str] = None
        self.responses_file: Optional[str] = None

    def compose(self) -> ComposeResult:
        yield Header()
        with VerticalScroll():
            yield Label("Combine Moodle dumps", id="title")
            yield Static(
                "[dim]Pick the two raw Moodle exports; the backend compiles them "
                "into one exam file under exams/.[/dim]"
            )
            with Horizontal(id="cm-grades"):
                yield Button("Pick grades file", id="pickgrades")
                yield Label("(none selected)", id="gradeslabel")
            with Horizontal(id="cm-responses"):
                yield Button("Pick responses file", id="pickresponses")
                yield Label("(none selected)", id="responseslabel")
            yield Label("Output name (optional):")
            yield Input(placeholder="auto-generated if blank", id="outputname")
            with Horizontal(id="cm-actions"):
                yield Button("Combine", id="combine", variant="primary")
                yield Button("Back [esc]", id="back")
            yield Static("", id="cmstatus")
        yield Footer()

    @on(Button.Pressed, "#pickgrades")
    def _pick_grades(self) -> None:
        self.app.push_screen(FilePickerScreen(kinds=["raw"]), self._grades_picked)

    def _grades_picked(self, filename: Optional[str]) -> None:
        if filename:
            self.grades_file = filename
            self.query_one("#gradeslabel", Label).update(filename)

    @on(Button.Pressed, "#pickresponses")
    def _pick_responses(self) -> None:
        self.app.push_screen(FilePickerScreen(kinds=["raw"]), self._responses_picked)

    def _responses_picked(self, filename: Optional[str]) -> None:
        if filename:
            self.responses_file = filename
            self.query_one("#responseslabel", Label).update(filename)

    @on(Button.Pressed, "#combine")
    async def _combine(self) -> None:
        if not self.grades_file or not self.responses_file:
            self.notify("Pick both a grades and a responses file", severity="warning")
            return
        output_name = self.query_one("#outputname", Input).value.strip() or None
        self.query_one("#cmstatus", Static).update("[dim]Combining...[/dim]")
        try:
            result = await self.api.combine_moodle(
                self.grades_file, self.responses_file, output_name
            )
        except APIError as exc:
            self.query_one("#cmstatus", Static).update("")
            self.notify(str(exc), severity="error", timeout=8)
            return
        self._show_combined(result)

    def _show_combined(self, result: Dict[str, Any]) -> None:
        dropped = result.get("dropped_columns", [])
        dropped_str = ", ".join(dropped) if dropped else "none"
        self.query_one("#cmstatus", Static).update(
            f"[b]Combined into {result.get('filename', '?')}[/b]  "
            f"{result.get('students', 0)} students, {result.get('questions', 0)} questions.\n"
            f"[dim]Dropped columns: {dropped_str}[/dim]\n"
            "[dim]Now available in the new-exam picker.[/dim]"
        )
        self.notify(f"Combined into {result.get('filename', '?')}", timeout=8)

    @on(Button.Pressed, "#back")
    def _back(self) -> None:
        self.action_back()

    def action_back(self) -> None:
        self.dismiss(None)


class GlobalBankScreen(TentanatorScreen):
    """App-wide reference question bank: status, import, reindex, semantic search."""

    BINDINGS = [("escape", "back", "Back")]

    def compose(self) -> ComposeResult:
        yield Header()
        with VerticalScroll():
            yield Label("Global question bank", id="title")
            yield Static("", id="bankstatus")
            with Horizontal(id="gb-actions"):
                yield Button("Import CSV", id="import")
                yield Button("Reindex", id="reindex")
            yield Label("Search the bank:")
            with Horizontal(id="gb-searchbar"):
                yield Input(placeholder="search query", id="searchquery")
                yield Select(
                    [("auto", "auto"), ("Swedish (se)", "se"), ("English (en)", "en")],
                    value="auto",
                    allow_blank=False,
                    id="searchlang",
                )
                yield Button("Search", id="search", variant="primary")
            yield Static("", id="searchstatus")
            yield DataTable(id="banktable")
        yield Footer()

    async def on_mount(self) -> None:
        self.query_one("#banktable", DataTable).add_columns(
            "Score", "QID", "Bank", "Question", "Answer"
        )
        await self._load_status()

    async def _load_status(self) -> None:
        try:
            status = await self.api.global_bank_status()
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        banks = status.get("banks", [])
        bank_str = ", ".join(f"{b['name']} ({b['questions']})" for b in banks) or "none"
        self.query_one("#bankstatus", Static).update(
            f"[b]Banks:[/b] {bank_str}\n"
            f"{status.get('total_questions', 0)} questions, "
            f"{status.get('indexed_vectors', 0)} indexed vectors"
        )

    @on(Button.Pressed, "#reindex")
    def _reindex_btn(self) -> None:
        self._reindex()

    @work
    async def _reindex(self) -> None:
        self.query_one("#searchstatus", Static).update("[dim]Reindexing...[/dim]")
        try:
            result = await self.api.global_bank_reindex()
        except APIError as exc:
            self.query_one("#searchstatus", Static).update("")
            self.notify(str(exc), severity="error", timeout=8)
            return
        self.query_one("#searchstatus", Static).update("")
        self.notify(
            f"Embedded {result.get('embedded', 0)} of "
            f"{result.get('total_questions', 0)} questions"
        )
        await self._load_status()

    @on(Button.Pressed, "#import")
    def _import_btn(self) -> None:
        self.app.push_screen(FilePickerScreen(kinds=["raw"]), self._bank_file_picked)

    def _bank_file_picked(self, filename: Optional[str]) -> None:
        if filename:
            self._import_bank(filename)

    @work
    async def _import_bank(self, filename: str) -> None:
        self.query_one("#searchstatus", Static).update("[dim]Importing...[/dim]")
        try:
            result = await self.api.global_bank_import(filename)
        except APIError as exc:
            self.query_one("#searchstatus", Static).update("")
            self.notify(str(exc), severity="error", timeout=8)
            return
        self.query_one("#searchstatus", Static).update("")
        self.notify(
            f"Imported {result.get('imported', 0)} questions into bank "
            f"'{result.get('bank', '?')}'. Run Reindex to embed."
        )
        await self._load_status()

    @on(Button.Pressed, "#search")
    @on(Input.Submitted, "#searchquery")
    def _search_btn(self) -> None:
        self._search()

    @work
    async def _search(self) -> None:
        query = self.query_one("#searchquery", Input).value.strip()
        if not query:
            self.notify("Enter a search query", severity="warning")
            return
        lang_val = str(self.query_one("#searchlang", Select).value)
        language = None if lang_val == "auto" else lang_val
        self.query_one("#searchstatus", Static).update("[dim]Searching...[/dim]")
        try:
            result = await self.api.global_bank_search(query, language)
        except APIError as exc:
            self.query_one("#searchstatus", Static).update("")
            self.notify(str(exc), severity="error", timeout=8)
            return
        detected = result.get("language")
        matches = result.get("matches", [])
        table = self.query_one("#banktable", DataTable)
        table.clear()
        for m in matches:
            table.add_row(
                f"{m.get('score', 0.0):.3f}",
                m.get("qid", ""),
                m.get("bank", ""),
                match_question(m, detected),
                match_answer(m, detected),
            )
        self.query_one("#searchstatus", Static).update(
            f"[dim]{len(matches)} match(es)  |  language: {detected or '?'}[/dim]"
        )

    @on(Button.Pressed, "#back")
    def _back(self) -> None:
        self.action_back()

    def action_back(self) -> None:
        self.dismiss(None)


class NewExamScreen(TentanatorScreen):
    """Wizard: choose an exam file then the id / input / output columns.

    Columns are pre-selected from the backend's auto-detection (`Response N` /
    `Points N` pairing); the user can adjust before creating.
    """

    BINDINGS = [("escape", "cancel", "Back")]

    def __init__(self) -> None:
        super().__init__()
        self._columns: List[str] = []
        self.picked: Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]] = (None, None)
        self.quizzes: List[Dict[str, Any]] = []
        # The sheet fetched from iExam (IExamFetch); its Daisy link is stored
        # only while that sheet is still the selected file.
        self.fetched: Optional[Dict[str, Any]] = None

    def compose(self) -> ComposeResult:
        yield Header()
        with VerticalScroll():
            yield Label("New exam", id="title")
            yield Label("From Daisy & iExam", classes="section")
            yield Static("", id="ne-dsv")
            yield SittingPicker()
            yield Select([], id="ne-quiz", prompt="iExam quiz")
            yield Button("Fetch from iExam", id="ne-fetch", variant="primary")
            yield Static("", id="ne-fetched")
            yield Label("Exam file:")
            yield Select([], id="examfile", prompt="Select an exam file")
            yield Static("", id="detectinfo")
            yield Label("ID columns (student identifier):")
            yield SelectionList(id="idcols")
            yield Label("Input columns (student responses):")
            yield SelectionList(id="inputcols")
            yield Label("Output columns (one per graded question):")
            yield SelectionList(id="outputcols")
            yield Label("Course (optional):")
            yield Input(placeholder="e.g. CS101", id="course")
            yield Label("Exam name (optional):")
            yield Input(placeholder="auto-generated if blank", id="examname")
            with Horizontal(id="exam-actions"):
                yield Button("Create", id="create", variant="primary")
                yield Button("Re-detect", id="redetect")
                yield Button("Cancel [esc]", id="cancel")
        yield Footer()

    async def on_mount(self) -> None:
        try:
            files = await self.api.list_exam_files()
            problem = dsv_problem(await self.api.dsv_status())
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        self.query_one("#examfile", Select).set_options([(e, e) for e in files])
        self.query_one("#ne-dsv", Static).update(f"[dim]{escape(problem)}[/dim]" if problem else
                                                 "[dim]Choose the course and the sitting: its "
                                                 "iExam quiz is downloaded and combined, and the "
                                                 "exam is linked to the sitting in Daisy.[/dim]")
        for wid in ("SittingPicker", "#ne-quiz", "#ne-fetch"):
            self.query_one(wid).display = problem is None

    async def on_sitting_picker_picked(self, event: SittingPicker.Picked) -> None:
        self.picked = (event.course, event.sitting)
        self.quizzes = []
        quiz = self.query_one("#ne-quiz", Select)
        quiz.set_options([])
        iexam = (event.sitting or {}).get("iexam_course_id")
        if not iexam:
            return
        try:
            self.quizzes = await self.api.iexam_quizzes(int(iexam))
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=10)
            return
        quiz.set_options([(q["name"], str(q["cmid"])) for q in self.quizzes])
        if len(self.quizzes) == 1:
            quiz.value = str(self.quizzes[0]["cmid"])
        elif not self.quizzes:
            self.notify("That iExam course has no quiz", severity="warning")

    @on(Button.Pressed, "#ne-fetch")
    def _fetch(self) -> None:
        course, sitting = self.picked
        cmid = self.query_one("#ne-quiz", Select).value
        if not course or not sitting or cmid is Select.BLANK:
            self.notify("Choose the course, the sitting and the quiz first", severity="warning")
            return
        self.query_one("#ne-fetch", Button).disabled = True
        self.query_one("#ne-fetched", Static).update(
            "[yellow]Downloading the reports from iExam; this can take a minute…[/yellow]")
        self.run_worker(self._do_fetch(
            {"cmid": int(str(cmid)), "course": course, "sitting": sitting}, sitting))

    async def _do_fetch(self, body: Dict[str, Any], sitting: Dict[str, Any]) -> None:
        try:
            fetched = await self.api.iexam_fetch(body)
            files = await self.api.list_exam_files()
        except APIError as exc:
            self.query_one("#ne-fetched", Static).update("")
            self.notify(str(exc), severity="error", timeout=10)
            return
        finally:
            self.query_one("#ne-fetch", Button).disabled = False
        self.fetched = fetched
        self.query_one("#examfile", Select).set_options([(e, e) for e in files])
        self.query_one("#examfile", Select).value = fetched["filename"]  # loads its columns
        if fetched.get("suggested_name"):
            self.query_one("#examname", Input).value = fetched["suggested_name"]
        if fetched.get("course"):
            self.query_one("#course", Input).value = fetched["course"]
        self.query_one("#ne-fetched", Static).update(
            f"Fetched {fetched['filename']} ({fetched.get('students', 0)} students, "
            f"{fetched.get('questions', 0)} questions); the exam will be linked to Daisy "
            f"sitting {escape(sitting_label(sitting))}.")

    @on(Select.Changed, "#examfile")
    async def _exam_chosen(self, event: Select.Changed) -> None:
        if event.value is Select.BLANK:
            return
        await self._load_columns(str(event.value))

    async def _load_columns(self, file: str) -> None:
        try:
            cols = await self.api.exam_columns(file)
            detected = await self.api.detect_columns(file)
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        self._columns = cols
        id_set = set(detected.get("id_columns", []))
        input_set = set(detected.get("input_columns", []))
        output_set = set(detected.get("output_columns", []))
        for sel_id, chosen in (
            ("#idcols", id_set),
            ("#inputcols", input_set),
            ("#outputcols", output_set),
        ):
            sl = self.query_one(sel_id, SelectionList)
            sl.clear_options()
            sl.add_options([Selection(c, c, c in chosen) for c in cols])
        self.query_one("#detectinfo", Static).update(
            f"[dim]Auto-detected {len(output_set)} question pair(s); adjust below if needed.[/dim]"
        )

    @on(Button.Pressed, "#redetect")
    async def _redetect(self) -> None:
        value = self.query_one("#examfile", Select).value
        if value is not Select.BLANK:
            await self._load_columns(str(value))

    def action_cancel(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed, "#cancel")
    def _cancel(self) -> None:
        self.action_cancel()

    @on(Button.Pressed, "#create")
    async def _create(self) -> None:
        examfile = self.query_one("#examfile", Select).value
        if examfile is Select.BLANK:
            self.notify("Pick an exam file first", severity="warning")
            return
        id_cols = list(self.query_one("#idcols", SelectionList).selected)
        input_cols = list(self.query_one("#inputcols", SelectionList).selected)
        output_cols = list(self.query_one("#outputcols", SelectionList).selected)
        if not input_cols or not output_cols:
            self.notify("Select at least one input and one output column", severity="warning")
            return
        name = self.query_one("#examname", Input).value.strip()
        course = self.query_one("#course", Input).value.strip()
        payload: Dict[str, Any] = {
            "exam_file": str(examfile),
            "id_columns": id_cols,
            "input_columns": input_cols,
            "output_columns": output_cols,
        }
        if name:
            payload["name"] = name
        if course:
            payload["course"] = course
        if self.fetched and self.fetched.get("filename") == str(examfile):
            payload["daisy_link"] = self.fetched.get("link")
        try:
            exam = await self.api.create_exam(payload)
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        self.dismiss(exam["name"])


# Grading --------------------------------------------------------------------


# One action per per-exam tab (Textual actions must be public methods).
class GradingScreen(TentanatorScreen):  # pylint: disable=too-many-public-methods
    """Grade one output column at a time; hub for the per-exam tabs."""

    BINDINGS = [
        ("escape", "back", "Back"),
        ("a", "suggest", "AI suggest"),
        ("s", "skip", "Skip"),
        ("e", "export", "Export"),
        ("r", "results", "Results"),
        ("b", "table", "Table"),
        ("c", "scheme", "Scheme"),
        ("m", "import_grades", "Import"),
        ("p", "pdf", "PDF"),
        ("t", "qsettings", "Question settings"),
        ("g", "graded", "Graded items"),
        ("x", "context_cols", "Context cols"),
        ("v", "second_pass", "Second pass"),
        ("i", "integration", "Integration"),
    ]

    def __init__(self, exam_name: str) -> None:
        super().__init__()
        self.exam_name = exam_name
        self.exam: Dict[str, Any] = {}
        self.rows: List[Dict[str, str]] = []
        self.id_columns: List[str] = []
        self.all_columns: List[str] = []
        self.current_col: Optional[str] = None
        self.ungraded: List[Dict[str, str]] = []
        self.index: int = 0
        self.suggestion: Optional[Dict[str, Any]] = None
        self.active_session: str = "default"
        # Ephemeral (not persisted): extra columns to show under the response so
        # another answer (e.g. a student-comments column) is visible while grading.
        self.context_cols: List[str] = []
        # When on, advancing to an ungraded response auto-requests an AI
        # suggestion (mirrors the web client's "auto AI-suggest" toggle).
        self.auto_suggest: bool = False
        self._cover_poll: Optional[Timer] = None

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal(id="navbar"):
            yield Button("settings [t]", id="nav-settings")
            yield Button("scheme [c]", id="nav-scheme")
            yield Button("import [m]", id="nav-import")
            yield Button("results [r]", id="nav-results")
            yield Button("table [b]", id="nav-table")
            yield Button("2nd pass [v]", id="nav-second-pass")
            yield Button("pdf [p]", id="nav-pdf")
            yield Button("integration [i]", id="nav-integration")
            yield Button("graded [g]", id="nav-graded")
            yield Button("context [x]", id="nav-context")
            yield Button("+questions", id="nav-addq")
        with Horizontal(id="metabar"):
            yield Label("Course:")
            yield Input(placeholder="e.g. CS101", id="course")
        yield Static("", id="coverbar")
        with Horizontal(id="topbar"):
            yield Select([], id="colselect", prompt="Question")
            yield Select([], id="sessionselect", prompt="Session")
            yield Button("session+", id="newsession")
            yield Button("random", id="samp-random")
            yield Button("maximin", id="samp-maximin")
            yield Button("export [e]", id="export")
        yield Static("", id="progress")
        with VerticalScroll(id="responsebox"):
            yield Static("", id="response")
        yield Static("", id="aibox")
        with Horizontal(id="gradebar"):
            yield Input(placeholder="grade e.g. 7.5 or 2+1.5", id="gradeinput")
            yield Button("AI suggest [a]", id="suggest")
            yield Button("save", id="save", variant="primary")
            yield Button("skip [s]", id="skip")
            yield Label("auto", id="autolabel")
            yield Switch(value=self.auto_suggest, id="autosuggest")
        yield Footer()

    async def on_mount(self) -> None:
        try:
            self.exam = await self.api.get_exam(self.exam_name)
            self.rows = await self.api.exam_rows(self.exam["exam_file"])
            self.all_columns = await self.api.exam_columns(self.exam["exam_file"])
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        self.id_columns = self.exam.get("id_columns", [])
        self.query_one("#course", Input).value = self.exam.get("course") or ""
        await self.refresh_sessions()
        self._set_columns()
        if self.current_col:
            await self.refresh_question()
        await self.refresh_cover()

    def _set_columns(self) -> None:
        out_cols = self.exam.get("output_columns", [])
        sel = self.query_one("#colselect", Select)
        sel.set_options([(c, c) for c in out_cols])
        if out_cols:
            keep = self.current_col if self.current_col in out_cols else out_cols[0]
            sel.value = keep
            self.current_col = keep

    async def reload(self) -> None:
        """Re-fetch the exam after a sub-screen may have changed it."""
        try:
            self.exam = await self.api.get_exam(self.exam_name)
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        self.id_columns = self.exam.get("id_columns", [])
        self.query_one("#course", Input).value = self.exam.get("course") or ""
        await self.refresh_sessions()
        self._set_columns()
        if self.current_col:
            await self.refresh_question()
        await self.refresh_cover()

    async def refresh_cover(self) -> None:
        """Persistent front-page reminder; hidden once the scan validates."""
        try:
            status: Optional[Dict[str, Any]] = await self.api.get_cover_scan(self.exam_name)
        except APIError:
            status = None
        coverbar = self.query_one("#coverbar", Static)
        ready = bool(status and status.get("state") == "ready")
        coverbar.display = bool(status) and not ready
        coverbar.update("" if ready else cover_text(status))
        checking = bool(status and status.get("state") == "checking")
        if checking and self._cover_poll is None:
            self._cover_poll = self.set_interval(COVER_POLL_SECONDS, self.refresh_cover)
        elif not checking and self._cover_poll is not None:
            self._cover_poll.stop()
            self._cover_poll = None

    def _open(self, screen: Screen) -> None:
        """Push a per-exam sub-screen and refresh on return."""
        self.app.push_screen(screen, lambda _r: self.run_worker(self.reload()))

    async def refresh_sessions(self) -> None:
        """Reload the session list and keep the active session valid."""
        try:
            sessions = await self.api.list_sessions(self.exam_name)
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        names = [s["name"] for s in sessions]
        sel = self.query_one("#sessionselect", Select)
        sel.set_options([(f"{s['name']} ({s['graded_count']})", s["name"]) for s in sessions])
        if self.active_session not in names:
            fallback = names[0] if names else "default"
            self.active_session = "default" if "default" in names else fallback
        if names:
            sel.value = self.active_session

    @on(Select.Changed, "#sessionselect")
    def _session_changed(self, event: Select.Changed) -> None:
        if event.value is not Select.BLANK:
            self.active_session = str(event.value)

    @on(Switch.Changed, "#autosuggest")
    def _autosuggest_changed(self, event: Switch.Changed) -> None:
        self.auto_suggest = event.value
        # Turning it on mid-question kicks off a suggestion for the current row.
        if self.auto_suggest and self.suggestion is None and self.ungraded:
            self.run_worker(self.action_suggest())

    @on(Input.Submitted, "#course")
    async def _save_course(self) -> None:
        course = self.query_one("#course", Input).value.strip()
        if (self.exam.get("course") or "") == course:
            return
        try:
            updated = await self.api.update_exam(self.exam_name, {"course": course})
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        self.exam["course"] = updated.get("course")
        self.notify("Course saved")

    @on(Button.Pressed, "#newsession")
    def _new_session_btn(self) -> None:
        self.action_new_session()

    @work
    async def action_new_session(self) -> None:
        """Prompt for a session name (blank = auto-named) and create it."""
        name = await self.app.push_screen_wait(TextPromptScreen("New session name (blank = auto)"))
        if name is None:
            return
        try:
            created = await self.api.create_session(self.exam_name, name.strip() or None)
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        self.active_session = created["name"]
        await self.refresh_sessions()
        self.notify(f"New session: {created['name']}")

    async def refresh_question(self) -> None:
        if not self.current_col:
            return
        question = self.exam.get("questions", {}).get(self.current_col, {})
        input_col = question.get("input_column", "")
        graded_ids = {gi["row_id"] for gi in question.get("graded_items", [])}
        sampling = question.get("sampling_result") or {}
        priority = list(sampling.get("selected_ids", []))

        candidates = [
            r for r in self.rows
            if row_id(r, self.id_columns) not in graded_ids
            and is_meaningful(r.get(input_col, ""))
        ]
        # Put sampled rows first so representative responses are graded early.
        candidates.sort(key=lambda r: (row_id(r, self.id_columns) not in priority,))
        self.ungraded = candidates
        self.index = 0
        self.suggestion = None
        await self.show_current()

    async def show_current(self) -> None:
        question = self.exam.get("questions", {}).get(self.current_col, {})
        input_col = question.get("input_column", "")
        total = len(self.rows)
        graded = len(question.get("graded_items", []))
        icl_ready = False
        try:
            status = await self.api.question_status(self.exam_name, self.current_col)
            icl_ready = bool(status.get("icl_ready"))
            icl = "yes" if icl_ready else "no"
        except APIError:
            icl = "?"
        self.query_one("#aibox", Static).update("")
        self.query_one("#gradeinput", Input).value = ""

        if not self.ungraded:
            self.query_one("#progress", Static).update(
                f"[b]{self.current_col}[/b]  -  all {total} rows handled  (graded {graded})"
            )
            self.query_one("#response", Static).update("Nothing left to grade for this question.")
            return

        row = self.ungraded[self.index]
        rid = row_id(row, self.id_columns)
        text = row.get(input_col, "")
        words = len(text.split())
        self.query_one("#progress", Static).update(
            f"[b]{self.current_col}[/b]  -  {self.index + 1}/{len(self.ungraded)} ungraded  "
            f"(graded {graded}/{total}, ICL ready: {icl})  -  id: {rid}"
        )
        body = f"[dim]({words} words)[/dim]\n\n{text}"
        for col in self.context_cols:
            if col == input_col:
                continue
            value = row.get(col, "") or "[dim](no value)[/dim]"
            body += f"\n\n[b]--- {col} ---[/b]\n{value}"
        self.query_one("#response", Static).update(body)
        # Auto AI-suggest on advance: only when enabled, ICL is ready, and we
        # have not already fetched a suggestion for this response.
        if self.auto_suggest and icl_ready and self.suggestion is None:
            await self.action_suggest()

    def _current_row_id(self) -> Optional[str]:
        if not self.ungraded:
            return None
        return row_id(self.ungraded[self.index], self.id_columns)

    @on(Select.Changed, "#colselect")
    async def _col_changed(self, event: Select.Changed) -> None:
        if event.value is Select.BLANK:
            return
        self.current_col = str(event.value)
        await self.refresh_question()

    @on(Button.Pressed, "#suggest")
    async def action_suggest(self) -> None:
        rid = self._current_row_id()
        if not rid or not self.current_col:
            return
        self.query_one("#aibox", Static).update("[dim]Asking the model...[/dim]")
        try:
            self.suggestion = await self.api.suggest(self.exam_name, self.current_col, rid)
        except APIError as exc:
            self.query_one("#aibox", Static).update("")
            self.notify(str(exc), severity="error", timeout=8)
            return
        grade = self.suggestion.get("grade", "")
        reasoning = self.suggestion.get("reasoning_summary") or ""
        box = f"[b]AI grade:[/b] {grade}"
        if reasoning:
            box += f"\n[dim]{reasoning}[/dim]"
        self.query_one("#aibox", Static).update(box)
        self.query_one("#gradeinput", Input).value = grade

    @on(Button.Pressed, "#save")
    async def _save_button(self) -> None:
        await self._save()

    @on(Input.Submitted, "#gradeinput")
    async def _save_submit(self) -> None:
        await self._save()

    async def _save(self) -> None:
        rid = self._current_row_id()
        if not rid or not self.current_col:
            return
        grade = self.query_one("#gradeinput", Input).value.strip()
        if not grade:
            self.notify("Enter a grade (or press 'a' for an AI suggestion)", severity="warning")
            return
        try:
            question = await self.api.grade(
                self.exam_name, self.current_col, rid, grade, self.active_session
            )
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        self.exam.setdefault("questions", {})[self.current_col] = question
        await self.refresh_sessions()
        # Drop the just-graded row from the queue and stay on the same index.
        del self.ungraded[self.index]
        if self.index >= len(self.ungraded):
            self.index = max(0, len(self.ungraded) - 1)
        self.suggestion = None
        await self.show_current()

    def action_skip(self) -> None:
        if self.ungraded:
            self.index = (self.index + 1) % len(self.ungraded)
            self.suggestion = None
            self.run_worker(self.show_current())

    @on(Button.Pressed, "#skip")
    def _skip_button(self) -> None:
        self.action_skip()

    @on(Button.Pressed, "#samp-random")
    async def _sample_random(self) -> None:
        await self._sample("random")

    @on(Button.Pressed, "#samp-maximin")
    async def _sample_maximin(self) -> None:
        await self._sample("maximin")

    async def _sample(self, algorithm: str) -> None:
        if not self.current_col:
            return
        self.notify(f"Sampling ({algorithm})...", timeout=3)
        try:
            result = await self.api.sampling(self.exam_name, self.current_col, algorithm)
            self.exam = await self.api.get_exam(self.exam_name)
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        self.notify(f"Selected {result.get('num_samples', 0)} representative samples")
        await self.refresh_question()

    @on(Button.Pressed, "#export")
    async def action_export(self) -> None:
        try:
            result = await self.api.export(self.exam_name)
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        self.notify(f"Exported to {result.get('path', '?')}", timeout=8)

    @on(Button.Pressed, "#nav-addq")
    async def action_add_questions(self) -> None:
        """Detect Response/Points pairs in the file and add any missing questions."""
        try:
            detected = await self.api.detect_columns(self.exam["exam_file"])
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        det_out = detected.get("output_columns", [])
        det_in = detected.get("input_columns", [])
        existing_out = self.exam.get("output_columns", [])
        extra = [c for c in existing_out if c not in det_out]
        output_columns = list(det_out) + extra
        questions = self.exam.get("questions", {})
        input_columns = list(det_in) + [questions.get(c, {}).get("input_column", "") for c in extra]
        id_columns = self.exam.get("id_columns") or detected.get("id_columns", [])
        missing = [c for c in det_out if c not in existing_out]
        if not missing:
            self.notify("No additional questions detected")
            return
        try:
            self.exam = await self.api.update_exam_columns(
                self.exam_name,
                {
                    "id_columns": id_columns,
                    "input_columns": input_columns,
                    "output_columns": output_columns,
                },
            )
            self.rows = await self.api.exam_rows(self.exam["exam_file"])
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        self.notify(f"Added {len(missing)} question(s)")
        self._set_columns()
        await self.refresh_question()

    @on(Button.Pressed, "#nav-settings")
    def action_qsettings(self) -> None:
        if self.current_col:
            self._open(QuestionSettingsScreen(self.exam_name, self.current_col))

    @on(Button.Pressed, "#nav-scheme")
    def action_scheme(self) -> None:
        self._open(SchemeScreen(self.exam_name))

    @on(Button.Pressed, "#nav-import")
    def action_import_grades(self) -> None:
        self._open(ImportScreen(self.exam_name))

    @on(Button.Pressed, "#nav-results")
    def action_results(self) -> None:
        self._open(ResultsScreen(self.exam_name))

    @on(Button.Pressed, "#nav-table")
    def action_table(self) -> None:
        self._open(TableScreen(self.exam_name))

    @on(Button.Pressed, "#nav-second-pass")
    def action_second_pass(self) -> None:
        self._open(SecondPassScreen(self.exam_name))

    @on(Button.Pressed, "#nav-context")
    def _context_btn(self) -> None:
        self.action_context_cols()

    @work
    async def action_context_cols(self) -> None:
        """Pick extra columns to show under the response (ephemeral, not saved)."""
        if not self.all_columns:
            self.notify("No columns to show", severity="warning")
            return
        current_input = ""
        if self.current_col:
            current_input = (
                self.exam.get("questions", {})
                .get(self.current_col, {})
                .get("input_column", "")
            )
        choices = [c for c in self.all_columns if c != current_input]
        chosen = await self.app.push_screen_wait(
            ColumnPickerScreen(choices, list(self.context_cols))
        )
        if chosen is None:
            return
        self.context_cols = chosen
        await self.show_current()

    @on(Button.Pressed, "#nav-pdf")
    def action_pdf(self) -> None:
        self._open(PdfScreen(self.exam_name))

    @on(Button.Pressed, "#nav-integration")
    def action_integration(self) -> None:
        self._open(DaisyScreen(self.exam_name))

    @on(Button.Pressed, "#nav-graded")
    def action_graded(self) -> None:
        if self.current_col:
            self._open(GradedListScreen(self.exam_name, self.current_col))

    def action_back(self) -> None:
        self.dismiss(None)


class MatchPickerScreen(ModalScreen[Optional[Dict[str, Any]]]):
    """Modal list of GlobalBankMatch results; dismisses with the chosen match."""

    BINDINGS = [("escape", "cancel", "Cancel")]

    def __init__(self, matches: List[Dict[str, Any]], language: Optional[str]) -> None:
        super().__init__()
        self.matches = matches
        self.language = language

    def compose(self) -> ComposeResult:
        with Vertical(id="matchbox"):
            yield Label("Pick a bank match (Enter to apply)")
            yield ListView(id="matches")
            yield Button("Cancel [esc]", id="cancel")

    async def on_mount(self) -> None:
        lv = self.query_one("#matches", ListView)
        for i, m in enumerate(self.matches):
            question = match_question(m, self.language)
            label = f"{m.get('score', 0.0):.3f}  {m.get('qid', '')}  -  {question}"
            await lv.append(ListItem(Label(label), name=str(i)))
        lv.focus()

    @on(ListView.Selected)
    def _selected(self, event: ListView.Selected) -> None:
        if event.item is not None and event.item.name is not None:
            self.dismiss(self.matches[int(event.item.name)])

    @on(Button.Pressed, "#cancel")
    def _cancel(self) -> None:
        self.dismiss(None)

    def action_cancel(self) -> None:
        self.dismiss(None)


class QuestionSettingsScreen(TentanatorScreen):
    """Edit a question's global-id link, exam text and sample answer."""

    BINDINGS = [
        ("escape", "back", "Back"),
        ("a", "auto_match", "Auto-match"),
    ]

    def __init__(self, exam_name: str, col: str) -> None:
        super().__init__()
        self.exam_name = exam_name
        self.col = col

    def compose(self) -> ComposeResult:
        yield Header()
        with VerticalScroll():
            yield Label(f"Question settings - {self.col}", id="title")
            yield Static(
                "[dim]Link the same question across exams to share graded examples.[/dim]"
            )
            with Horizontal(id="qs-match"):
                yield Button("Auto-match from bank [a]", id="automatch")
                yield Select(
                    [("auto", "auto"), ("Swedish (se)", "se"), ("English (en)", "en")],
                    value="auto",
                    allow_blank=False,
                    id="matchlang",
                )
            yield Label("Global question id:")
            yield Input(placeholder="e.g. pvt_q37_version_control", id="globalid")
            yield Label("Exam question text:")
            yield TextArea(id="examtext")
            yield Label("Sample answer (optional):")
            yield TextArea(id="sampleanswer")
            with Horizontal(id="qs-actions"):
                yield Button("Save", id="save", variant="primary")
                yield Button("Back [esc]", id="back")
        yield Footer()

    async def on_mount(self) -> None:
        try:
            exam = await self.api.get_exam(self.exam_name)
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        q = exam.get("questions", {}).get(self.col, {})
        self.query_one("#globalid", Input).value = q.get("global_question_id") or ""
        self.query_one("#examtext", TextArea).text = q.get("exam_question", "")
        self.query_one("#sampleanswer", TextArea).text = q.get("sample_answer", "")

    @on(Button.Pressed, "#automatch")
    def _automatch_btn(self) -> None:
        self.action_auto_match()

    @work
    async def action_auto_match(self) -> None:
        """Embed the question's answers, rank the bank and fill from a chosen match."""
        lang_val = str(self.query_one("#matchlang", Select).value)
        language = None if lang_val == "auto" else lang_val
        self.notify("Matching against the global bank...", timeout=3)
        try:
            result = await self.api.auto_match(self.exam_name, self.col, language)
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        detected = result.get("language")
        matches = result.get("matches", [])
        if not matches:
            self.notify("No bank matches found", severity="warning")
            return
        chosen = await self.app.push_screen_wait(MatchPickerScreen(matches, detected))
        if chosen is None:
            return
        # Fill the fields; the user can still edit before saving.
        self.query_one("#globalid", Input).value = chosen.get("qid") or ""
        self.query_one("#examtext", TextArea).text = match_question(chosen, detected)
        self.query_one("#sampleanswer", TextArea).text = match_answer(chosen, detected)
        await self._persist()
        self.notify("Filled and saved from bank match")

    async def _persist(self) -> bool:
        """Save the current field values via put_question; returns success."""
        meta = {
            "global_question_id": self.query_one("#globalid", Input).value.strip(),
            "exam_question": self.query_one("#examtext", TextArea).text,
            "sample_answer": self.query_one("#sampleanswer", TextArea).text,
        }
        try:
            await self.api.put_question(self.exam_name, self.col, meta)
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return False
        return True

    @on(Button.Pressed, "#save")
    async def _save(self) -> None:
        if await self._persist():
            self.notify("Question settings saved")
            self.dismiss(None)

    @on(Button.Pressed, "#back")
    def _back(self) -> None:
        self.action_back()

    def action_back(self) -> None:
        self.dismiss(None)


class GradedListScreen(TentanatorScreen):
    """List a question's graded items and remove (ungrade) a mistaken one."""

    BINDINGS = [
        ("escape", "back", "Back"),
        ("d", "remove", "Remove"),
    ]

    def __init__(self, exam_name: str, col: str) -> None:
        super().__init__()
        self.exam_name = exam_name
        self.col = col

    def compose(self) -> ComposeResult:
        yield Header()
        yield Label(f"Graded items - {self.col}  (Enter/d to remove)", id="title")
        yield ListView(id="graded")
        yield Footer()

    async def on_mount(self) -> None:
        await self._refresh()

    async def _refresh(self) -> None:
        lv = self.query_one("#graded", ListView)
        await lv.clear()
        try:
            exam = await self.api.get_exam(self.exam_name)
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        items = exam.get("questions", {}).get(self.col, {}).get("graded_items", [])
        if not items:
            await lv.append(ListItem(Label("(nothing graded yet)")))
            return
        for gi in items:
            await lv.append(
                ListItem(Label(f"{gi['row_id']}  ->  {gi['grade']}"), name=gi["row_id"])
            )

    @on(ListView.Selected)
    async def _selected(self, event: ListView.Selected) -> None:
        if event.item is not None and event.item.name:
            await self._ungrade(event.item.name)

    async def action_remove(self) -> None:
        item = self.query_one("#graded", ListView).highlighted_child
        if item is not None and item.name:
            await self._ungrade(item.name)

    async def _ungrade(self, rid: str) -> None:
        try:
            await self.api.ungrade(self.exam_name, self.col, rid)
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        self.notify(f"Removed grade for {rid}")
        await self._refresh()

    def action_back(self) -> None:
        self.dismiss(None)


class SchemeScreen(TentanatorScreen):
    """Question config table + readable grade-scheme DSL editor.

    The DSL grammar lives in the backend; this screen round-trips text through
    `/api/scheme/emit` and `/api/scheme/parse`.
    """

    BINDINGS = [("escape", "back", "Back")]

    def __init__(self, exam_name: str) -> None:
        super().__init__()
        self.exam_name = exam_name
        self.cfg_rows: List[Tuple[str, Dict[str, Input]]] = []
        # Loaded position per column, preserved on save (not editable here).
        self.cfg_pos: Dict[str, int] = {}

    def compose(self) -> ComposeResult:
        yield Header()
        with VerticalScroll():
            yield Label(
                "Question config (var / group / type: mc, sc, essay, code, comment / max)",
                id="title",
            )
            yield Vertical(id="cfgrows")
            with Horizontal(id="cfg-actions"):
                yield Button("Save config", id="saveconfig")
            yield Label("Grade scheme (DSL)")
            yield Static(
                "[dim]One per line: const name = value | name = expr | "
                "when cond -> grade | total_var: x | default_grade: x | "
                "round_up: 0.5 on total (adds 0.5 to one listed scheme var at a time)[/dim]"
            )
            yield TextArea(id="schemetext")
            with Horizontal(id="scheme-actions"):
                yield Button("Preview", id="preview")
                yield Button("Save scheme", id="savescheme", variant="primary")
            yield Static("", id="schemepreview")
        yield Footer()

    async def on_mount(self) -> None:
        try:
            exam = await self.api.get_exam(self.exam_name)
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        questions = exam.get("questions", {})
        container = self.query_one("#cfgrows", Vertical)
        for col in exam.get("output_columns", []):
            q = questions.get(col, {})
            # The backend supplies the suggested var (Points N -> pN); show it as-is.
            self.cfg_pos[col] = int(q.get("position", 0) or 0)
            inputs = {
                "var": Input(value=q.get("var", ""), classes="cfgin"),
                "group": Input(value=q.get("group", ""), classes="cfgin"),
                "qtype": Input(value=q.get("qtype", ""), classes="cfgin"),
                "max": Input(value=str(q.get("max_points", 0) or 0), classes="cfgnum"),
            }
            self.cfg_rows.append((col, inputs))
            await container.mount(
                Horizontal(
                    Label(col, classes="cfgcol"),
                    inputs["var"],
                    inputs["group"],
                    inputs["qtype"],
                    inputs["max"],
                    classes="cfgrow",
                )
            )
        scheme = exam.get("scheme")
        if scheme:
            try:
                text = await self.api.scheme_emit(scheme)
            except APIError:
                text = ""
        else:
            text = ""
        self.query_one("#schemetext", TextArea).text = text

    def _gather_config(self) -> List[Dict[str, Any]]:
        updates: List[Dict[str, Any]] = []
        for col, inputs in self.cfg_rows:
            try:
                max_points = float(inputs["max"].value or 0)
            except ValueError:
                max_points = 0.0
            updates.append({
                "col": col,
                "var": inputs["var"].value.strip(),
                "group": inputs["group"].value.strip(),
                "qtype": inputs["qtype"].value.strip(),
                "max_points": max_points,
                "position": self.cfg_pos.get(col, 0),
            })
        return updates

    @on(Button.Pressed, "#saveconfig")
    async def _save_config(self) -> None:
        try:
            await self.api.put_questions_config(self.exam_name, self._gather_config())
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        self.notify("Question config saved")

    @on(Button.Pressed, "#preview")
    async def _preview(self) -> None:
        text = self.query_one("#schemetext", TextArea).text
        try:
            scheme = await self.api.scheme_parse(text)
            await self.api.put_questions_config(self.exam_name, self._gather_config())
            preview = await self.api.preview_results(self.exam_name, scheme)
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        dist = preview.get("distribution", {})
        dist_str = "  ".join(f"{g}:{c}" for g, c in sorted(dist.items()))
        complete = preview.get("complete", 0)
        total = preview.get("total_students", 0)
        self.query_one("#schemepreview", Static).update(
            f"[b]Preview[/b]  {len(preview.get('results', []))} students  |  "
            f"complete {complete}/{total}  |  {dist_str}"
        )

    @on(Button.Pressed, "#savescheme")
    async def _save_scheme(self) -> None:
        text = self.query_one("#schemetext", TextArea).text
        try:
            scheme = await self.api.scheme_parse(text)
            await self.api.put_questions_config(self.exam_name, self._gather_config())
            await self.api.put_scheme(self.exam_name, scheme)
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        self.notify("Scheme saved")

    def action_back(self) -> None:
        self.dismiss(None)


class ImportScreen(TentanatorScreen):
    """Map a graded sheet's columns to questions, preview/apply, resolve conflicts."""

    BINDINGS = [("escape", "back", "Back")]

    def __init__(self, exam_name: str) -> None:
        super().__init__()
        self.exam_name = exam_name
        self.output_columns: List[str] = []
        self.map_selects: List[Tuple[str, Select]] = []
        self.conflicts: List[Dict[str, Any]] = []
        # The file carries the export state column: ids and columns come from it.
        self.auto = False

    def compose(self) -> ComposeResult:
        yield Header()
        with VerticalScroll():
            yield Label("Import grades", id="title")
            yield Label("Import file (in exams/):")
            yield Select([], id="impfile", prompt="Select a file")
            with Horizontal(id="imp-auto"):
                yield Static("", id="impauto")
                yield Button("Map manually", id="manual")
            yield Label("ID column in import file:")
            yield Select([], id="idcol", prompt="Select id column")
            yield Label("Map import columns to questions:")
            yield Vertical(id="mappings")
            with Horizontal(id="imp-actions"):
                yield Button("Preview", id="preview")
                yield Button("Apply", id="apply", variant="primary")
            yield Static("", id="impsummary")
            yield Label("Unresolved conflicts:")
            yield Vertical(id="conflicts")
        yield Footer()

    async def on_mount(self) -> None:
        try:
            exam = await self.api.get_exam(self.exam_name)
            files = await self.api.list_exam_files()
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        self.output_columns = exam.get("output_columns", [])
        self.query_one("#impfile", Select).set_options([(f, f) for f in files])
        self._set_auto(False)
        await self._load_conflicts()

    def _set_auto(self, auto: bool, summary: Optional[Dict[str, Any]] = None) -> None:
        self.auto = auto
        self.query_one("#imp-auto", Horizontal).display = auto
        for widget_id in ("#idcol", "#mappings"):
            self.query_one(widget_id).disabled = auto
        if auto and summary is not None:
            self.query_one("#impauto", Static).update(
                f"[b]Exported by Tentanator[/b]: {len(summary.get('mappings', []))} question "
                "column(s) mapped automatically; only cells changed on both sides since "
                "export are conflicts."
            )
            self._show_summary("Preview", summary)

    @on(Button.Pressed, "#manual")
    def _map_manually(self) -> None:
        self._set_auto(False)
        self.query_one("#impsummary", Static).update("")

    @on(Select.Changed, "#impfile")
    async def _file_chosen(self, event: Select.Changed) -> None:
        if event.value is Select.BLANK:
            return
        try:
            cols = await self.api.exam_columns(str(event.value))
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        self.query_one("#idcol", Select).set_options([(c, c) for c in cols])
        container = self.query_one("#mappings", Vertical)
        await container.remove_children()
        self.map_selects = []
        options = [("Skip this column", "_skip")] + [(c, c) for c in cols]
        for out_col in self.output_columns:
            sel = Select(options, prompt="Skip this column", allow_blank=False, value="_skip")
            self.map_selects.append((out_col, sel))
            await container.mount(Horizontal(Label(out_col, classes="mapcol"), sel))
        self.query_one("#impsummary", Static).update("")
        try:
            summary = await self.api.import_preview(self.exam_name, {"file": str(event.value)})
        except APIError:
            summary = {}
        self._set_auto(bool(summary.get("snapshot")), summary)

    def _build_req(self) -> Optional[Dict[str, Any]]:
        file = self.query_one("#impfile", Select).value
        if self.auto and file is not Select.BLANK:
            return {"file": str(file)}
        idcol = self.query_one("#idcol", Select).value
        if file is Select.BLANK or idcol is Select.BLANK:
            self.notify("Pick a file and id column", severity="warning")
            return None
        mappings = [
            {"column": str(sel.value), "output_col": out_col}
            for out_col, sel in self.map_selects
            if sel.value not in (Select.BLANK, "_skip")
        ]
        if not mappings:
            self.notify("Map at least one column", severity="warning")
            return None
        return {"file": str(file), "id_column": str(idcol), "mappings": mappings}

    @on(Button.Pressed, "#preview")
    async def _preview(self) -> None:
        req = self._build_req()
        if req is None:
            return
        try:
            summary = await self.api.import_preview(self.exam_name, req)
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        self._show_summary("Preview", summary)

    @on(Button.Pressed, "#apply")
    async def _apply(self) -> None:
        req = self._build_req()
        if req is None:
            return
        try:
            summary = await self.api.import_apply(self.exam_name, req)
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        self._show_summary("Applied", summary)
        await self._load_conflicts()

    def _show_summary(self, kind: str, summary: Dict[str, Any]) -> None:
        self.query_one("#impsummary", Static).update(
            f"[b]{kind}[/b]  {summary.get('new', 0)} new, {summary.get('updated', 0)} updated, "
            f"{summary.get('same', 0)} unchanged, "
            f"{summary.get('conflict', 0)} conflict(s), {summary.get('skipped', 0)} skipped, "
            f"{summary.get('unknown_ids', 0)} unknown id(s)"
        )

    async def _load_conflicts(self) -> None:
        container = self.query_one("#conflicts", Vertical)
        await container.remove_children()
        try:
            self.conflicts = await self.api.get_conflicts(self.exam_name)
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        if not self.conflicts:
            await container.mount(Static("[dim]No unresolved conflicts.[/dim]"))
            return
        for i, c in enumerate(self.conflicts):
            await container.mount(
                Horizontal(
                    Label(
                        f"{c['row_id']} / {c['output_col']}: "
                        f"existing={c['existing_grade']}  incoming={c['incoming_grade']}",
                        classes="conflictlabel",
                    ),
                    Button(f"Keep {c['existing_grade']}", id=f"keep-{i}",
                           classes="conflictbtn"),
                    Button(f"Use {c['incoming_grade']}", id=f"use-{i}",
                           classes="conflictbtn"),
                    classes="conflictrow",
                )
            )

    @on(Button.Pressed, ".conflictbtn")
    async def _conflict_button(self, event: Button.Pressed) -> None:
        # Scoped to the dynamically-created conflict buttons; the static
        # #preview / #apply buttons have their own dedicated handlers.
        bid = event.button.id or ""
        if bid.startswith("keep-"):
            await self._resolve(int(bid[len("keep-"):]), "existing")
        elif bid.startswith("use-"):
            await self._resolve(int(bid[len("use-"):]), "incoming")

    async def _resolve(self, idx: int, choose: str) -> None:
        if idx >= len(self.conflicts):
            return
        c = self.conflicts[idx]
        try:
            await self.api.resolve_conflict(
                self.exam_name,
                {"output_col": c["output_col"], "row_id": c["row_id"], "choose": choose},
            )
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        self.notify("Conflict resolved")
        await self._load_conflicts()

    def action_back(self) -> None:
        self.dismiss(None)


class ResultsScreen(TentanatorScreen):
    """Computed results table, distribution and exports."""

    BINDINGS = [("escape", "back", "Back")]

    def __init__(self, exam_name: str) -> None:
        super().__init__()
        self.exam_name = exam_name

    def compose(self) -> ComposeResult:
        yield Header()
        with VerticalScroll():
            yield Label("Results", id="title")
            with Horizontal(id="res-actions"):
                yield Button("Export XLSX", id="exp-xlsx")
                yield Button("Export Daisy", id="exp-daisy")
                yield Button("Export CSV", id="exp-csv")
                yield Button("Results PDF", id="exp-pdf")
                yield Button("Second pass", id="second-pass")
            yield Static("", id="summary")
            yield DataTable(id="resultstable")
        yield Footer()

    async def on_mount(self) -> None:
        table = self.query_one("#resultstable", DataTable)
        table.add_columns("ID", "Grade", "Total", "Estimate", "Complete")
        try:
            data = await self.api.get_results(self.exam_name)
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        if not data.get("has_scheme"):
            self.query_one("#summary", Static).update(
                "No grade scheme yet - set one on the Scheme tab to compute final grades."
            )
            return
        dist = data.get("distribution", {})
        dist_str = "  ".join(f"{g}:{c}" for g, c in sorted(dist.items()))
        summary = (
            f"{len(data.get('results', []))} students  |  "
            f"complete {data.get('complete', 0)}/{data.get('total_students', 0)}  |  "
            f"{data.get('unresolved_conflicts', 0)} unresolved conflict(s)  |  {dist_str}"
        )
        stats = data.get("stats")
        if stats:
            summary += (
                f"\nmean {stats.get('mean', 0):.1f}  median {stats.get('median', 0):.1f}  "
                f"min {stats.get('min', 0):.1f}  max {stats.get('max', 0):.1f}  "
                f"σ {stats.get('stdev', 0):.1f}"
            )
        self.query_one("#summary", Static).update(summary)
        for r in data.get("results", []):
            est = ", ".join(r.get("estimated", [])) or "-"
            table.add_row(
                r.get("id", ""),
                grade_label(r),
                f"{r.get('total', 0):.1f}",
                est,
                "yes" if r.get("complete") else "...",
            )

    async def _download(self, fn: str) -> None:
        try:
            if fn == "xlsx":
                res = await self.api.export(self.exam_name)
            elif fn == "daisy":
                res = await self.api.export_daisy(self.exam_name)
            else:
                res = await self.api.export_csv(self.exam_name)
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        self.notify(f"Exported to {res.get('path', '?')}", timeout=8)

    @on(Button.Pressed, "#exp-xlsx")
    async def _xlsx(self) -> None:
        await self._download("xlsx")

    @on(Button.Pressed, "#exp-daisy")
    async def _daisy(self) -> None:
        await self._download("daisy")

    @on(Button.Pressed, "#exp-csv")
    async def _csv(self) -> None:
        await self._download("csv")

    @on(Button.Pressed, "#exp-pdf")
    def _pdf(self) -> None:
        self.app.push_screen(PdfScreen(self.exam_name))

    @on(Button.Pressed, "#second-pass")
    def _second_pass(self) -> None:
        self.app.push_screen(SecondPassScreen(self.exam_name))

    def action_back(self) -> None:
        self.dismiss(None)


PDF_POLL_SECONDS = 3.0
COVER_POLL_SECONDS = 4.0


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def _cover_mismatch_text(status: Dict[str, Any], scan: str, students: str,
                         detailed: bool) -> str:
    missing = status.get("missing_ids") or []
    unexpected = status.get("unexpected_ids") or []
    text = (f"[red]Front pages in {scan} do not match the roster: "
            f"{status.get('cover_count') or 0} covers for {students}, "
            f"{len(missing)} missing, {len(unexpected)} unexpected.[/red]")
    if not detailed:
        return text + " [dim]See the PDF tab for IDs.[/dim]"
    if missing:
        text += f"\nStudents without a cover ({len(missing)}): {escape(', '.join(missing))}"
    if unexpected:
        text += f"\nCovers not on the roster ({len(unexpected)}): {escape(', '.join(unexpected))}"
    return text


def cover_text(status: Optional[Dict[str, Any]], detailed: bool = False) -> str:
    """Front-page scan validation (``CoverStatus``) as Rich markup."""
    if not status:
        return ""
    state = status.get("state")
    scan = escape(str(status.get("scanned_pdf")))
    students = _plural(int(status.get("roster_count") or 0), "student")
    err = escape(str(status.get("error")))
    texts = {
        "missing": (f"[yellow]Daisy front pages: {err}. Upload the scan again.[/yellow]"
                    if status.get("error") else
                    "[yellow]Daisy front pages not uploaded yet. Upload the scan as soon as it "
                    "is available so student IDs can be checked early (PDF tab).[/yellow]"),
        "checking": (f"[yellow]Checking front pages in {scan} against {students}; "
                     "this can take several minutes…[/yellow]"),
        "unavailable": f"[red]Could not check front pages in {scan}: {err}[/red]",
        "ready": (f"[green]Front pages validated: {scan} has a cover for each of the "
                  f"{students}.[/green]"),
    }
    if state in texts:
        return texts[str(state)]
    return _cover_mismatch_text(status, scan, students, detailed)


def pdf_job_text(job: Optional[Dict[str, Any]]) -> str:
    """One-line status of a results-PDF job (``PdfJob`` from the backend)."""
    if not job:
        return ""
    status = job.get("status")
    if status == "running":
        scan = job.get("scanned_pdf")
        cover = f" with covers from {escape(scan)}" if scan else ""
        return (f"[yellow]Rendering{cover} (started {job.get('started_at', '?')[:19]}). "
                "Runs in the background; you can leave this screen.[/yellow]")
    if status == "failed":
        return f"[red]Failed: {escape(str(job.get('error')))}[/red]"
    text = (f"[green]PDF ready: {escape(str(job.get('filename')))}[/green] "
            f"({job.get('students', '?')} students)")
    scan = job.get("scanned_pdf")
    text += (f". Covers from {escape(str(scan))}." if scan
             else ". Generated without cover pages.")
    missing = job.get("covers_missing") or []
    if missing:
        text += f"\n[dim]No cover page for {len(missing)}: {escape(', '.join(missing))}[/dim]"
    return text


class PdfScreen(TentanatorScreen):
    """Daisy front-page scan (linked + validated) and the results PDF."""

    BINDINGS = [("escape", "back", "Back")]

    def __init__(self, exam_name: str) -> None:
        super().__init__()
        self.exam_name = exam_name
        self.job: Optional[Dict[str, Any]] = None
        self.cover: Optional[Dict[str, Any]] = None
        self._poll: Optional[Timer] = None
        self._cover_poll: Optional[Timer] = None

    def compose(self) -> ComposeResult:
        yield Header()
        with VerticalScroll():
            yield Label("Daisy front pages", id="title")
            yield Static(
                "[dim]Upload the scanned front pages as soon as they are available. Every "
                "cover ID is checked against the roster; only an exact match is used.[/dim]"
            )
            yield Static("", id="coverstatus")
            yield Label("Linked scan:")
            yield Select([], id="scan", prompt="No scan linked")
            with Horizontal(id="cover-actions"):
                yield Button("Upload scan", id="uploadscan")
                yield Button("Unlink", id="unlinkscan")
            yield Label("Results PDF", id="pdftitle")
            with Horizontal(id="pdf-actions"):
                yield Button("Generate PDF", id="gen", variant="primary")
                yield Button("With cover pages", id="gencover")
                yield Button("Download", id="download")
            yield Static("", id="pdfstatus")
        yield Footer()

    async def on_mount(self) -> None:
        # The render runs in the backend, so leaving this screen is safe; on
        # return, pick up the latest job and resume polling if it still runs.
        await self._refresh_job()
        await self._load_scans()
        await self._refresh_cover()

    async def _load_scans(self) -> None:
        try:
            scans = await self.api.list_scans()
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        self.query_one("#scan", Select).set_options([(f, f) for f in scans])

    async def _refresh_cover(self) -> None:
        try:
            self._show_cover(await self.api.get_cover_scan(self.exam_name))
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)

    def _show_cover(self, status: Dict[str, Any]) -> None:
        was_checking = bool(self.cover and self.cover.get("state") == "checking")
        self.cover = status
        state = status.get("state")
        self.query_one("#coverstatus", Static).update(cover_text(status, detailed=True))
        linked = status.get("scanned_pdf")
        # The resulting Select.Changed is ignored by _scan_changed: it equals
        # the linked scan (or is blank).
        try:
            self.query_one("#scan", Select).value = linked if linked else Select.BLANK
        except InvalidSelectValueError:
            pass
        self.query_one("#unlinkscan", Button).disabled = not linked
        running = bool(self.job and self.job.get("status") == "running")
        self.query_one("#gencover", Button).disabled = running or state != "ready"
        checking = state == "checking"
        if checking and self._cover_poll is None:
            self._cover_poll = self.set_interval(COVER_POLL_SECONDS, self._refresh_cover)
        elif not checking and self._cover_poll is not None:
            self._cover_poll.stop()
            self._cover_poll = None
        if was_checking and state == "ready":
            self.notify("Front pages validated", timeout=8)
        elif was_checking and state in ("invalid", "unavailable"):
            self.notify("Front pages do not validate; see the IDs listed", severity="error",
                        timeout=10)

    async def _link(self, scan: Optional[str]) -> None:
        try:
            self._show_cover(await self.api.set_cover_scan(self.exam_name, scan))
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)

    @on(Select.Changed, "#scan")
    async def _scan_changed(self, event: Select.Changed) -> None:
        if event.value is Select.BLANK:
            return
        if self.cover and event.value == self.cover.get("scanned_pdf"):
            return
        await self._link(str(event.value))

    @on(Button.Pressed, "#unlinkscan")
    async def _unlink(self) -> None:
        await self._link(None)

    @on(Button.Pressed, "#uploadscan")
    def _upload(self) -> None:
        self.app.push_screen(FilePickerScreen("scans"), self._scan_uploaded)

    def _scan_uploaded(self, filename: Optional[str]) -> None:
        if filename:
            self.run_worker(self._link_uploaded(filename))

    async def _link_uploaded(self, filename: str) -> None:
        await self._load_scans()
        await self._link(filename)

    @on(Button.Pressed, "#gen")
    async def _generate(self) -> None:
        await self._do_generate(None)

    @on(Button.Pressed, "#gencover")
    async def _generate_cover(self) -> None:
        if not self.cover or self.cover.get("state") != "ready":
            self.notify("Needs a validated front-page scan", severity="warning")
            return
        await self._do_generate(str(self.cover.get("scanned_pdf")))

    async def _do_generate(self, scan: Optional[str]) -> None:
        try:
            self._show(await self.api.export_results_pdf(self.exam_name, scan))
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)

    async def _refresh_job(self) -> None:
        try:
            self._show(await self.api.results_pdf_job(self.exam_name))
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)

    def _show(self, job: Optional[Dict[str, Any]]) -> None:
        was_running = bool(self.job and self.job.get("status") == "running")
        self.job = job
        status = job.get("status") if job else None
        running = status == "running"
        if running and self._poll is None:
            self._poll = self.set_interval(PDF_POLL_SECONDS, self._refresh_job)
        elif not running and self._poll is not None:
            self._poll.stop()
            self._poll = None
        self.query_one("#gen", Button).disabled = running
        ready = bool(self.cover and self.cover.get("state") == "ready")
        self.query_one("#gencover", Button).disabled = running or not ready
        self.query_one("#pdfstatus", Static).update(pdf_job_text(job))
        if was_running and status == "done":
            self.notify("Results PDF ready", timeout=8)
        elif was_running and status == "failed":
            self.notify(f"Results PDF failed: {job.get('error')}", severity="error", timeout=10)

    @on(Button.Pressed, "#download")
    async def _download(self) -> None:
        filename = self.job.get("filename") if self.job else None
        if not filename or self.job.get("status") != "done":
            self.notify("Generate a PDF first", severity="warning")
            return
        try:
            res = await self.api.download_graded(filename)
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        self.notify(f"Downloaded to {res.get('path', '?')}", timeout=8)

    def action_back(self) -> None:
        self.dismiss(None)


DAISY_MODES = [
    ("Add (students already graded in Daisy keep their grade)", "LAGG_TILL"),
    ("Replace the grades of the students in the sheet", "ERSATT"),
    ("Replace, and clear students missing from the sheet", "ERSATT_OCH_TOM"),
]
DAISY_ACTION_LABEL = {"grades": "Grades", "graded_pdf": "Graded PDF"}


def submission_text(sub: Dict[str, Any]) -> str:
    """One line for a ``DaisySubmission`` (audit log entry)."""
    mode = f" ({sub['mode']})" if sub.get("mode") else ""
    outcome = (f"failed: {sub['error']}" if sub.get("error")
               else f"Daisy answered {sub.get('status_code') or '?'}")
    return (f"{str(sub.get('at', ''))[:16].replace('T', ' ')}: "
            f"{DAISY_ACTION_LABEL.get(sub.get('action', ''), '?')}{mode}, "
            f"{sub.get('students', 0)} students, {sub.get('file', '')}; {outcome}")


def _counts(qs: List[Dict[str, Any]]) -> str:
    total = sum(q.get("students", 0) for q in qs)
    per = ", ".join(f"{q['label']}: {q['students']}" for q in qs)
    return f"{total}{f' ({per})' if per else ''}"


def points_text(p: Dict[str, Any]) -> str:
    """Summary of an ``IExamPoints`` pull."""
    text = (f"Took {_counts(p['pulled'])} points from iExam" if p.get("pulled")
            else "No new points in iExam")
    if p.get("conflicts"):
        text += (f"; {p['conflicts']} graded differently here and in iExam, queued as "
                 "conflicts on the Import tab")
    left = p.get("still_ungraded") or []
    return text + (f". Still needs grading: {_counts(left)} answers." if left
                   else ". Every answer is graded.")


class DaisyScreen(TentanatorScreen):  # pylint: disable=too-many-instance-attributes
    """Daisy for one exam: its sitting (linked when the exam was created from
    Daisy; changeable here), the scan from Daisy validated as the front pages,
    and reporting grades / the graded PDF to Daisy. Submitting needs every
    blocker cleared (the backend re-checks them)."""

    BINDINGS = [("escape", "back", "Back")]

    def __init__(self, exam_name: str) -> None:
        super().__init__()
        self.exam_name = exam_name
        self.link: Optional[Dict[str, Any]] = None
        self.picked: Optional[Dict[str, Any]] = None
        self.preview: Optional[Dict[str, Any]] = None
        self.problem: Optional[str] = None
        self.changing = False
        self.points: Optional[Dict[str, Any]] = None
        self._cover_poll: Optional[Timer] = None

    def compose(self) -> ComposeResult:
        yield Header()
        with VerticalScroll():
            yield Label("iExam & Daisy integration", id="title")
            yield Static("", id="dy-dsv")
            yield Label("Daisy sitting", classes="section")
            yield Static("", id="dy-link")
            yield SittingPicker()
            with Horizontal(classes="dy-actions"):
                yield Button("Link this sitting", id="dy-savelink", variant="primary")
                yield Button("Change sitting", id="dy-change")
                yield Button("Unlink", id="dy-unlink")
            yield Label("Front pages from Daisy", classes="section")
            yield Static("", id="dy-cover")
            yield Button("Fetch scan from Daisy", id="dy-fetchscan")
            yield Label("Points graded in iExam", classes="section")
            yield Static("[dim]Pulls points graded directly in iExam (e.g. by a colleague). "
                         "Compared with iExam as last read: changes there are taken unless the "
                         "answer was also graded differently here, which becomes a conflict. "
                         "Nothing graded here is overwritten.[/dim]", id="dy-pointsinfo")
            yield Static("", id="dy-points")
            yield Button("Pull points from iExam", id="dy-checkpoints")
            yield Label("Report to Daisy", classes="section")
            yield Static("", id="dy-preview")
            yield Select(DAISY_MODES, id="dy-mode", value="LAGG_TILL", allow_blank=False)
            with Horizontal(classes="dy-actions"):
                yield Button("Import grades into Daisy", id="dy-grades", variant="primary")
                yield Button("Upload graded PDF to Daisy", id="dy-pdf")
            yield Static("", id="dy-history")
            yield DataTable(id="dy-rows")
        yield Footer()

    async def on_mount(self) -> None:
        self.query_one("#dy-rows", DataTable).add_columns("PERSONID", "Grade")
        try:
            self.problem = dsv_problem(await self.api.dsv_status())
            self.link = await self.api.get_daisy_link(self.exam_name)
            exam = await self.api.get_exam(self.exam_name)
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        self.query_one("#dy-dsv", Static).update(
            f"[yellow]{escape(self.problem)}[/yellow]" if self.problem else "")
        self.query_one(SittingPicker).set_code(exam.get("course") or "")
        self.query_one("#dy-fetchscan", Button).disabled = self.problem is not None
        self._show_link()
        await self._refresh_cover()
        await self._refresh_preview()

    def _show_link(self) -> None:
        l = self.link
        text = (f"Daisy sitting {l['examtillf_id']} (course offering {l['momenttillf_id']})"
                + (f", iExam course {l['iexam_course_id']}" if l.get("iexam_course_id") else "")
                if l else "No sitting linked yet.")
        self.query_one("#dy-link", Static).update(text)
        picking = self.problem is None and (l is None or self.changing)
        self.query_one(SittingPicker).display = picking
        self.query_one("#dy-savelink", Button).display = picking
        self.query_one("#dy-change", Button).display = (
            self.problem is None and l is not None and not self.changing)
        self.query_one("#dy-unlink", Button).display = l is not None
        self.query_one("#dy-checkpoints", Button).disabled = (
            self.problem is not None or not (l or {}).get("iexam_course_id"))

    def on_sitting_picker_picked(self, event: SittingPicker.Picked) -> None:
        self.picked = event.sitting

    async def _save_link(self, link: Optional[Dict[str, Any]]) -> None:
        try:
            self.link = await self.api.set_daisy_link(self.exam_name, link)
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        self.changing = False
        self._show_link()
        await self._refresh_preview()

    @on(Button.Pressed, "#dy-savelink")
    async def _link(self) -> None:
        if not self.picked:
            self.notify("Find the course and choose the sitting first", severity="warning")
            return
        p = self.picked
        await self._save_link({"momenttillf_id": p["momenttillf_id"],
                               "examtillf_id": p["examtillf_id"],
                               "iexam_course_id": p.get("iexam_course_id")})

    @on(Button.Pressed, "#dy-change")
    def _change(self) -> None:
        self.changing = True
        self._show_link()

    @on(Button.Pressed, "#dy-unlink")
    async def _unlink(self) -> None:
        await self._save_link(None)

    @on(Button.Pressed, "#dy-fetchscan")
    def _fetch_scan(self) -> None:
        if not self.link:
            self.notify("Link a Daisy sitting first", severity="warning")
            return
        self.query_one("#dy-fetchscan", Button).disabled = True
        self.query_one("#dy-cover", Static).update(
            "[yellow]Downloading the scan from Daisy; this can take a few minutes…[/yellow]")
        self.run_worker(self._do_fetch_scan())

    async def _do_fetch_scan(self) -> None:
        try:
            await self.api.daisy_fetch_scan(self.exam_name)
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=10)
        self.query_one("#dy-fetchscan", Button).disabled = False
        await self._refresh_cover()
        await self._refresh_preview()

    @on(Button.Pressed, "#dy-checkpoints")
    def _pull_points(self) -> None:
        self.query_one("#dy-checkpoints", Button).disabled = True
        self.query_one("#dy-points", Static).update(
            "[yellow]Downloading the reports from iExam; this can take a minute…[/yellow]")
        self.run_worker(self._do_pull_points())

    async def _do_pull_points(self) -> None:
        try:
            self.points = await self.api.iexam_points(self.exam_name)
        except APIError as exc:
            self.query_one("#dy-points", Static).update("")
            self.notify(str(exc), severity="error", timeout=10)
            return
        finally:
            self.query_one("#dy-checkpoints", Button).disabled = False
        self.query_one("#dy-points", Static).update(escape(points_text(self.points)))
        await self._refresh_preview()

    async def _refresh_cover(self) -> None:
        try:
            status = await self.api.get_cover_scan(self.exam_name)
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        self.query_one("#dy-cover", Static).update(cover_text(status, detailed=True))
        checking = status.get("state") == "checking"
        if checking and self._cover_poll is None:
            self._cover_poll = self.set_interval(COVER_POLL_SECONDS, self._refresh_cover)
        elif not checking and self._cover_poll is not None:
            self._cover_poll.stop()
            self._cover_poll = None
            await self._refresh_preview()

    async def _refresh_preview(self) -> None:
        try:
            pv = await self.api.daisy_preview(self.exam_name)
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        self.preview = pv
        if not self.points:
            last = pv.get("last_iexam_pull")
            self.query_one("#dy-points", Static).update(
                f"[dim]Last pulled {str(last)[:16].replace('T', ' ')}.[/dim]" if last
                else "[dim]Not pulled since the exam was created.[/dim]")
        rows = pv.get("rows") or []
        lines = [f"- {escape(b)}" for b in pv.get("blockers") or []]
        if not lines:
            lines.append("[green]Ready to import the grades.[/green]")
        if pv.get("pdf_blockers"):
            lines.append("Graded PDF upload:")
            lines += [f"- {escape(b)}" for b in pv["pdf_blockers"]]
        pdf = f"; results PDF {escape(str(pv['results_pdf']))}" if pv.get("results_pdf") else ""
        lines.append(f"[dim]{len(rows)} students, first column {pv.get('id_column')}{pdf}.[/dim]")
        self.query_one("#dy-preview", Static).update("\n".join(lines))
        grades = self.query_one("#dy-grades", Button)
        upload = self.query_one("#dy-pdf", Button)
        grades.disabled = not pv.get("can_submit_grades")
        upload.disabled = not pv.get("can_upload_pdf")
        history = [escape(submission_text(x)) for x in pv.get("submissions") or []]
        self.query_one("#dy-history", Static).update(
            "Sent to Daisy before:\n" + "\n".join(history) if history else "")
        table = self.query_one("#dy-rows", DataTable)
        table.clear()
        for r in rows:
            table.add_row(r.get("id", ""), r.get("grade", ""))

    @on(Button.Pressed, "#dy-grades")
    async def _send_grades(self) -> None:
        await self._send("grades")

    @on(Button.Pressed, "#dy-pdf")
    async def _send_pdf(self) -> None:
        await self._send("graded_pdf")

    async def _send(self, action: str) -> None:
        """WRITE to Daisy; the backend refuses unless every blocker is clear."""
        pv = self.preview or {}
        body: Dict[str, Any] = {"fingerprint": pv.get("fingerprint", "")}
        if action == "grades":
            body["mode"] = str(self.query_one("#dy-mode", Select).value)
        for wid in ("#dy-grades", "#dy-pdf"):
            self.query_one(wid, Button).disabled = True
        try:
            sent = (await self.api.daisy_submit_grades(self.exam_name, body) if action == "grades"
                    else await self.api.daisy_upload_pdf(self.exam_name, body))
            self.notify(f"{submission_text(sent)}. Check the result in Daisy.", timeout=15)
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=15)
        finally:
            await self._refresh_preview()

    def action_back(self) -> None:
        self.dismiss(None)


class ColumnPickerScreen(ModalScreen[Optional[List[str]]]):
    """Multi-select of exam columns; dismisses with the chosen list (or None)."""

    BINDINGS = [("escape", "cancel", "Cancel")]

    def __init__(self, columns: List[str], selected: List[str]) -> None:
        super().__init__()
        self.columns = columns
        self.selected = set(selected)

    def compose(self) -> ComposeResult:
        with Vertical(id="pickbox"):
            yield Label("Show columns alongside the response (space to toggle)")
            yield SelectionList(id="collist")
            with Horizontal(id="pickactions"):
                yield Button("Apply", id="apply", variant="primary")
                yield Button("Cancel [esc]", id="cancel")

    def on_mount(self) -> None:
        sl = self.query_one("#collist", SelectionList)
        sl.add_options(
            [Selection(c, c, c in self.selected) for c in self.columns]
        )
        sl.focus()

    @on(Button.Pressed, "#apply")
    def _apply(self) -> None:
        sl = self.query_one("#collist", SelectionList)
        self.dismiss(list(sl.selected))

    @on(Button.Pressed, "#cancel")
    def _cancel(self) -> None:
        self.dismiss(None)

    def action_cancel(self) -> None:
        self.dismiss(None)


class StudentResponsesScreen(ModalScreen[None]):
    """Read-only per-question responses + points for one student."""

    BINDINGS = [("escape", "cancel", "Cancel")]

    def __init__(self, student: Dict[str, Any]) -> None:
        super().__init__()
        self.student = student

    def compose(self) -> ComposeResult:
        sid = self.student.get("id", "")
        grade = grade_label(self.student)
        total = self.student.get("total", 0.0)
        with Vertical(id="respbox"):
            yield Label(f"{sid}  -  grade {grade}  -  total {total:.1f}")
            with VerticalScroll(id="respscroll"):
                yield Static(self._render(), id="resptext")
            yield Button("Close [esc]", id="cancel")

    def _render(self) -> str:
        parts: List[str] = []
        for i, q in enumerate(self.student.get("questions", [])):
            label = q.get("label") or f"Q{i + 1}"
            pts = q.get("points")
            pts_s = "-" if pts is None else f"{pts}/{q.get('max', 0)}"
            est = " [dim](estimated)[/dim]" if q.get("estimated") else ""
            response = q.get("response", "") or "[dim](no response)[/dim]"
            parts.append(f"[b]{label}[/b]  {pts_s}{est}\n{response}")
        return "\n\n".join(parts)

    @on(Button.Pressed, "#cancel")
    def _cancel(self) -> None:
        self.dismiss(None)

    def action_cancel(self) -> None:
        self.dismiss(None)


class TableScreen(TentanatorScreen):
    """Full graded matrix: every student x question; drill into the responses."""

    BINDINGS = [("escape", "back", "Back")]

    def __init__(self, exam_name: str) -> None:
        super().__init__()
        self.exam_name = exam_name
        self.students: List[Dict[str, Any]] = []

    def compose(self) -> ComposeResult:
        yield Header()
        with VerticalScroll():
            yield Label("Table", id="title")
            yield Static(
                "[dim]Points per question (incl. auto-zeroed; * = estimated). "
                "Enter on a row to read the responses.[/dim]"
            )
            yield Static("", id="tablesummary")
            yield DataTable(id="fulltable")
        yield Footer()

    async def on_mount(self) -> None:
        table = self.query_one("#fulltable", DataTable)
        table.cursor_type = "row"
        try:
            data = await self.api.render_data(self.exam_name)
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        self.students = data.get("students", [])
        if not self.students:
            self.query_one("#tablesummary", Static).update("No students in this exam yet.")
            return
        headers = self.students[0].get("questions", [])
        labels = [q.get("label") or f"Q{i + 1}" for i, q in enumerate(headers)]
        table.add_columns("ID", "Grade", "Total", *labels)
        for i, student in enumerate(self.students):
            cells = [self._fmt_points(q) for q in student.get("questions", [])]
            table.add_row(
                student.get("id", ""),
                grade_label(student),
                f"{student.get('total', 0.0):.1f}",
                *cells,
                key=str(i),
            )
        self.query_one("#tablesummary", Static).update(f"{len(self.students)} students")

    @staticmethod
    def _fmt_points(question: Dict[str, Any]) -> str:
        pts = question.get("points")
        if pts is None:
            return "-"
        star = "*" if question.get("estimated") else ""
        return f"{pts}/{question.get('max', 0)}{star}"

    @on(DataTable.RowSelected)
    def _row_selected(self, event: DataTable.RowSelected) -> None:
        key = event.row_key.value if event.row_key is not None else None
        if key is None:
            return
        student = self.students[int(key)]
        self.app.push_screen(StudentResponsesScreen(student))

    def action_back(self) -> None:
        self.dismiss(None)


# Second pass ------------------------------------------------------------------


def fmt_pts(value: Optional[float]) -> str:
    """Compact point formatting (`0.5`, `2`); `-` for none."""
    return "-" if value is None else f"{value:g}"


def lift_text(lift: Dict[str, Any]) -> str:
    """Human label for a GradeLift: where the points come from and the result."""
    source = lift.get("source")
    where = {"any": "any question", "group": f"group {lift.get('key', '')}"}.get(
        str(source), str(lift.get("key", "")))
    return f"{where}: +{fmt_pts(lift.get('points'))} → {lift.get('grade', '')}"


@dataclass
class SecondPassImportPlan:
    """A dry-run review-sheet import awaiting confirmation."""

    file: str
    summary: Dict[str, Any] = field(default_factory=dict)


def import_summary_text(plan: SecondPassImportPlan) -> str:
    """Render a SecondPassImport summary (dry run or applied)."""
    s = plan.summary
    head = "Applied" if s.get("applied") else "Dry run of"
    changed = s.get("changed", [])
    conflicts = s.get("conflicts", [])
    invalid = s.get("invalid", [])
    lines = [
        f"[b]{head} {escape(plan.file)}[/b]: {len(changed)} point change(s), "
        f"{len(conflicts)} conflict(s), {s.get('unchanged', 0)} unchanged, "
        f"{s.get('blank', 0)} blank, {len(invalid)} invalid"
    ]
    if changed:
        lines.append("[b]Point changes[/b]")
        lines += [
            f"  {escape(c['id'])}  {escape(c['col'])}: "
            f"{escape(c.get('before') or '(none)')} → {escape(c['after'])}"
            for c in changed
        ]
    if conflicts:
        lines.append("[b]Conflicts[/b] (stored points changed since export; queued, not written)")
        lines += [
            f"  {escape(c['id'])}  {escape(c['col'])}: stored "
            f"{escape(c.get('before') or '(none)')}, sheet {escape(c['after'])}"
            for c in conflicts
        ]
    grade_changes = s.get("grade_changes", [])
    if grade_changes:
        lines.append("[b]Grade changes[/b]")
        lines += [
            f"  {escape(g['id'])}: {escape(g['before'])} → {escape(g['after'])}"
            for g in grade_changes
        ]
    if invalid:
        lines.append("[b]Invalid rows (skipped)[/b]")
        lines += [f"  {escape(msg)}" for msg in invalid]
    return "\n".join(lines)


class SecondPassScreen(TentanatorScreen):
    """Students within a margin of a better grade; review sheet export/import."""

    BINDINGS = [
        ("escape", "back", "Back"),
        ("n", "margin", "Margin"),
        ("f", "refresh", "Refresh"),
        ("e", "export_sheet", "Export sheet"),
        ("i", "import_sheet", "Import sheet"),
    ]

    def __init__(self, exam_name: str) -> None:
        super().__init__()
        self.exam_name = exam_name
        self.margin: float = 1.0
        self.students: List[Dict[str, Any]] = []
        self.plan: Optional[SecondPassImportPlan] = None

    def compose(self) -> ComposeResult:
        yield Header()
        with VerticalScroll():
            yield Label("Second pass", id="title")
            yield Static(
                "[dim]Students within the margin of a better grade, closest first. "
                "Enter on a row to re-read the answers that still have headroom.[/dim]"
            )
            with Horizontal(id="sp-actions"):
                yield Button("margin [n]", id="sp-margin")
                yield Button("refresh [f]", id="sp-refresh")
                yield Button("export sheet [e]", id="sp-export")
                yield Button("import sheet [i]", id="sp-import")
            yield Static("", id="spsummary")
            yield DataTable(id="sptable")
            yield Static("", id="spimport")
            with Horizontal(id="spimp-actions"):
                yield Button("Apply import", id="sp-apply", variant="primary", disabled=True)
                yield Button("Discard", id="sp-discard", disabled=True)
        yield Footer()

    async def on_mount(self) -> None:
        table = self.query_one("#sptable", DataTable)
        table.cursor_type = "row"
        table.add_columns("ID", "Grade", "Total", "Gap", "Lifts alone", "Complete")
        await self.reload()

    async def reload(self) -> None:
        table = self.query_one("#sptable", DataTable)
        table.clear()
        summary = self.query_one("#spsummary", Static)
        try:
            data = await self.api.second_pass(self.exam_name, self.margin)
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        if not data.get("has_scheme"):
            self.students = []
            summary.update(
                "No grade scheme yet - set one on the Scheme tab to find borderline students."
            )
            return
        self.students = data.get("students", [])
        transitions: Dict[str, int] = {}
        for st in self.students:
            key = f"{st.get('grade', '')}→{st['gap'].get('next_grade', '')}"
            transitions[key] = transitions.get(key, 0) + 1
        trans = "  ".join(f"{k}: {v}" for k, v in transitions.items())
        text = (
            f"{len(self.students)} student(s) within {fmt_pts(self.margin)} pt of a better "
            f"grade" + (f"  |  {trans}" if trans else "")
        )
        rounding = data.get("rounding")
        if rounding:
            rule = f"round_up: {fmt_pts(rounding['points'])} on {', '.join(rounding['vars'])}"
            text = (
                f"[yellow]Rounding is on ({escape(rule)}). Grades here are already rounded and "
                "students it lifted are not listed; the margin is graded points needed beyond "
                "the rounded grade.[/yellow]\n" + text
            )
        summary.update(text)
        for i, st in enumerate(self.students):
            gap = st["gap"]
            alone = sum(1 for q in st.get("questions", []) if q.get("lift") is not None)
            table.add_row(
                st.get("id", ""),
                f"{st.get('grade', '')} → {gap.get('next_grade', '')}",
                f"{st.get('total', 0.0):.2f}",
                f"+{fmt_pts(gap.get('points'))}",
                str(alone),
                "yes" if st.get("complete") else "incomplete",
                key=str(i),
            )

    @on(DataTable.RowSelected, "#sptable")
    def _row_selected(self, event: DataTable.RowSelected) -> None:
        key = event.row_key.value if event.row_key is not None else None
        if key is None:
            return
        student = self.students[int(key)]
        self.app.push_screen(
            SecondPassStudentScreen(self.exam_name, self.margin, student),
            lambda _r: self.run_worker(self.reload()),
        )

    @on(Button.Pressed, "#sp-margin")
    def _margin_btn(self) -> None:
        self.action_margin()

    @work
    async def action_margin(self) -> None:
        value = await self.app.push_screen_wait(
            TextPromptScreen("Margin: max points from a better grade", fmt_pts(self.margin))
        )
        if value is None:
            return
        try:
            margin = float(value.replace(",", "."))
        except ValueError:
            margin = 0.0
        if margin <= 0:
            self.notify("Margin must be a positive number", severity="warning")
            return
        self.margin = margin
        await self.reload()

    @on(Button.Pressed, "#sp-refresh")
    async def action_refresh(self) -> None:
        await self.reload()

    @on(Button.Pressed, "#sp-export")
    async def action_export_sheet(self) -> None:
        try:
            res = await self.api.export_second_pass(self.exam_name, self.margin)
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        self.notify(
            f"Review sheet saved to {res.get('path', '?')}. Edit the highlighted points "
            "in place, then import it here [i].",
            timeout=12,
        )

    @on(Button.Pressed, "#sp-import")
    def action_import_sheet(self) -> None:
        self.app.push_screen(
            FilePickerScreen(kinds=["exams"]),
            lambda f: self.run_worker(self._dry_run(f)) if f else None,
        )

    async def _dry_run(self, file: str) -> None:
        try:
            summary = await self.api.second_pass_import(self.exam_name, file, dry_run=True)
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        self.plan = SecondPassImportPlan(file=file, summary=summary)
        self.query_one("#spimport", Static).update(import_summary_text(self.plan))
        has_changes = bool(summary.get("changed") or summary.get("conflicts"))
        self.query_one("#sp-apply", Button).disabled = not has_changes
        self.query_one("#sp-discard", Button).disabled = False
        if not has_changes:
            self.notify("Nothing to apply: no changed points in the sheet", timeout=6)

    @on(Button.Pressed, "#sp-apply")
    async def _apply(self) -> None:
        if self.plan is None:
            return
        try:
            summary = await self.api.second_pass_import(self.exam_name, self.plan.file)
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        self.plan = SecondPassImportPlan(file=self.plan.file, summary=summary)
        self.query_one("#spimport", Static).update(import_summary_text(self.plan))
        self._reset_import_buttons()
        self.plan = None
        queued = len(summary.get("conflicts", []))
        self.notify(
            f"Applied {len(summary.get('changed', []))} point change(s)"
            + (f"; {queued} conflict(s) queued on the Import screen" if queued else "")
        )
        await self.reload()

    @on(Button.Pressed, "#sp-discard")
    def _discard(self) -> None:
        self.plan = None
        self.query_one("#spimport", Static).update("")
        self._reset_import_buttons()

    def _reset_import_buttons(self) -> None:
        self.query_one("#sp-apply", Button).disabled = True
        self.query_one("#sp-discard", Button).disabled = True

    def action_back(self) -> None:
        self.dismiss(None)


class SecondPassStudentScreen(TentanatorScreen):
    """One borderline student: questions with headroom, responses, regrade."""

    BINDINGS = [("escape", "back", "Back")]

    def __init__(self, exam_name: str, margin: float, student: Dict[str, Any]) -> None:
        super().__init__()
        self.exam_name = exam_name
        self.margin = margin
        self.student = student

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static("", id="sphead")
        yield Static(
            "[dim]Questions below max. Enter on a row to set new points.[/dim]"
        )
        yield DataTable(id="spqtable")
        with VerticalScroll(id="spresp"):
            yield Static("", id="spresptext")
        yield Footer()

    async def on_mount(self) -> None:
        table = self.query_one("#spqtable", DataTable)
        table.cursor_type = "row"
        table.add_columns("Question", "Group", "Points", "Alone lifts")
        self._show_student()

    def _show_student(self) -> None:
        st = self.student
        gap = st["gap"]
        pooled = [lift_text(lift) for lift in gap.get("lifts", []) if lift["source"] != "question"]
        incomplete = "" if st.get("complete") else "  [yellow](incomplete)[/yellow]"
        self.query_one("#sphead", Static).update(
            f"[b]{escape(st.get('id', ''))}[/b]  {st.get('grade', '')} → "
            f"{gap.get('next_grade', '')}  total {st.get('total', 0.0):.2f}  "
            f"needs +{fmt_pts(gap.get('points'))}{incomplete}"
            + ("\n" + "   ".join(pooled) if pooled else "")
        )
        table = self.query_one("#spqtable", DataTable)
        table.clear()
        for i, q in enumerate(st.get("questions", [])):
            pts = q.get("points")
            lift = q.get("lift")
            table.add_row(
                q.get("label") or q.get("col", ""),
                q.get("group", "") or "-",
                f"{'ungraded' if pts is None else fmt_pts(pts)}/{fmt_pts(q.get('max'))}",
                "-" if lift is None else f"+{fmt_pts(lift)} → {gap.get('next_grade', '')}",
                key=str(i),
            )
        self._show_response(0)

    def _show_response(self, idx: int) -> None:
        qs = self.student.get("questions", [])
        text = self.query_one("#spresptext", Static)
        if not 0 <= idx < len(qs):
            text.update("")
            return
        q = qs[idx]
        response = q.get("response", "") or ""
        text.update(
            f"[b]{escape(q.get('label') or q.get('col', ''))}[/b]\n"
            + (escape(response) if response.strip() else "[dim](no response)[/dim]")
        )

    @on(DataTable.RowHighlighted, "#spqtable")
    def _highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.row_key is not None and event.row_key.value is not None:
            self._show_response(int(event.row_key.value))

    @on(DataTable.RowSelected, "#spqtable")
    def _row_selected(self, event: DataTable.RowSelected) -> None:
        if event.row_key is not None and event.row_key.value is not None:
            self._regrade(int(event.row_key.value))

    @work
    async def _regrade(self, idx: int) -> None:
        q = self.student["questions"][idx]
        current = "" if q.get("points") is None else fmt_pts(q.get("points"))
        value = await self.app.push_screen_wait(TextPromptScreen(
            f"New points for {q.get('label') or q['col']} (max {fmt_pts(q.get('max'))})",
            current,
        ))
        if value is None or not value.strip():
            return
        try:
            await self.api.grade(self.exam_name, q["col"], self.student["id"], value.strip())
            data = await self.api.second_pass(self.exam_name, self.margin)
        except APIError as exc:
            self.notify(str(exc), severity="error", timeout=8)
            return
        updated = next(
            (s for s in data.get("students", []) if s.get("id") == self.student["id"]), None)
        if updated is None:
            self.notify(
                f"{self.student['id']} is no longer within {fmt_pts(self.margin)} pt "
                "of a better grade",
                timeout=8,
            )
            self.dismiss(None)
            return
        self.student = updated
        self._show_student()
        self.notify("Saved")

    def action_back(self) -> None:
        self.dismiss(None)


class TentanatorTUI(App):
    """Top-level app holding the shared API client."""

    CSS = """
    #title { padding: 1 2; text-style: bold; }
    #exams, #workspaces, #graded { height: 1fr; border: round $primary; margin: 0 1; }
    #actions { height: auto; padding: 1 2; }
    #navbar { height: auto; padding: 0 1; }
    #metabar { height: auto; padding: 0 1; }
    #metabar Label { padding: 1 1; }
    #topbar { height: auto; padding: 1 1; }
    #colselect { width: 28; }
    #sessionselect { width: 22; }
    #progress { padding: 1 2; }
    #coverbar { padding: 0 2; height: auto; }
    .section { padding: 1 2 0 2; text-style: bold; }
    .dy-actions { height: auto; padding: 0 1; }
    #dy-rows { height: auto; max-height: 20; margin: 0 1; }
    #dy-link, #dy-cover, #dy-preview, #dy-history, #ne-dsv, #ne-fetched,
    #dy-points, #dy-pointsinfo {
        padding: 0 2; height: auto;
    }
    #coverstatus { padding: 1 2; height: auto; }
    #pdftitle { padding: 1 2; text-style: bold; }
    #cover-actions, #pdf-actions { height: auto; padding: 0 1; }
    #responsebox { height: 1fr; border: round $primary; margin: 0 1; padding: 1; }
    #aibox { padding: 1 2; height: auto; }
    #gradebar { height: auto; padding: 1 1; }
    #gradeinput { width: 1fr; }
    #autolabel { padding: 1 0; }
    Button { margin: 0 1; }
    #promptbox {
        width: 60; height: auto; padding: 1 2;
        border: thick $primary; background: $surface;
    }
    #promptactions { height: auto; padding-top: 1; }
    .cfgrow { height: auto; padding: 0 1; }
    .cfgcol { width: 22; padding: 1 0; }
    .cfgin { width: 16; }
    .cfgnum { width: 8; }
    .mapcol { width: 30; padding: 1 0; }
    #imp-auto { height: auto; padding: 0 1; }
    #impauto { width: 1fr; padding: 1 0; }
    .conflictrow { height: auto; padding: 0 1; }
    .conflictlabel { width: 1fr; padding: 1 0; }
    #resultstable { height: 1fr; margin: 0 1; }
    #fulltable { height: 1fr; margin: 0 1; }
    #tablesummary { padding: 0 2; }
    #sp-actions, #spimp-actions { height: auto; padding: 0 1; }
    #spsummary, #spimport, #sphead { padding: 0 2; height: auto; }
    #sptable { height: 1fr; min-height: 10; margin: 0 1; }
    #spqtable { height: auto; max-height: 45%; margin: 0 1; }
    #spresp { height: 1fr; border: round $primary; margin: 0 1; padding: 0 1; }
    #pickbox {
        width: 70; height: 80%; padding: 1 2;
        border: thick $primary; background: $surface;
    }
    #collist { height: 1fr; border: round $primary; margin: 1 0; }
    #pickactions { height: auto; }
    #respbox {
        width: 90%; height: 85%; padding: 1 2;
        border: thick $primary; background: $surface;
    }
    #respscroll { height: 1fr; border: round $primary; margin: 1 0; }
    #banktable { height: 1fr; margin: 0 1; }
    #searchquery { width: 1fr; }
    #searchlang, #matchlang { width: 22; }
    #gradeslabel, #responseslabel { padding: 1 1; }
    #matchbox {
        width: 90%; height: 80%; padding: 1 2;
        border: thick $primary; background: $surface;
    }
    #matches { height: 1fr; border: round $primary; margin: 1 0; }
    TextArea { height: 10; margin: 0 1; }
    """

    BINDINGS = [("ctrl+q", "quit", "Quit")]

    def __init__(self, api: Optional[TentanatorAPI] = None) -> None:
        super().__init__()
        self.api = api or TentanatorAPI()

    def on_mount(self) -> None:
        self.push_screen(ExamListScreen())

    async def on_unmount(self) -> None:
        await self.api.aclose()


def main() -> None:
    """Entry point."""
    TentanatorTUI().run()


if __name__ == "__main__":
    main()
