"""Frozen S3b political-reply comparison. Never opens an optimizer."""

from ..s3a import VERSION as CONTROL

VERSION = "s3b-704-political-reply-v1"
ARMS = {"search": CONTROL, "political": VERSION}
RULES = {"greedy": "Greedy", "one_step": "OneStep"}
PILOT = 2026422100000
SOURCE = 2026422200000
ROOTS = 1024
WIDTH = 512
