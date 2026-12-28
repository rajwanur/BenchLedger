"""Two-tier extraction package (deterministic tables + pluggable unstructured text readers)."""

from modelinfo.extractor.verifier import deduplicate_entries, extract_from_document, verify_entry

__all__ = ["deduplicate_entries", "extract_from_document", "verify_entry"]
