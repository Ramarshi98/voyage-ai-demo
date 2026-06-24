"""Convenience entry point: runs both ingest scripts back to back.

Usage:
    python -m ingest.ingest_all
"""
from ingest import ingest_doc_qa, ingest_fraud_aml


def main() -> None:
    ingest_doc_qa.main()
    ingest_fraud_aml.main()


if __name__ == "__main__":
    main()
