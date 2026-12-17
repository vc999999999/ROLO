"""Reject credentials and private paths before any candidate or public export."""

from html import unescape
from io import BytesIO
import re
from zipfile import ZipFile

from ..checks import require
from ..grade import read_submission

PRIVATE = re.compile(
    r"\b(?:sk-|gh[pousr]_|github_pat_|AKIA|xox[baprs]-|Bearer\s+)[A-Za-z0-9._-]{12,}"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"""|\b(?:api[_-]?key|password|secret|access[_-]?token)\s*["']?\s*[:=]\s*["']?[^\s,]{5}"""
    r"|(?<!\w)/(?:Users|home|private|root|tmp|var/folders)/|[A-Z]:\\+Users\\+|sandbox:/|file://|localhost|127\.0\.0\.1"
    r"|encrypted_content",
    re.I,
)


def check_text(data):
    require(not PRIVATE.search(data.decode("utf-8", errors="replace")), "private or sensitive content")


def check_file(name, data):
    check_text(data)
    if name.endswith(".xlsx"):
        read_submission(data)
        with ZipFile(BytesIO(data)) as book:
            for member in book.namelist():
                contents = book.read(member)
                check_text(contents)
                if member.endswith((".xml", ".rels")):
                    check_text(unescape(contents.decode("utf-8")).encode())
