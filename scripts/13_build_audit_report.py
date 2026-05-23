import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils.audit import build_audit_report

if __name__ == "__main__":
    text = build_audit_report()
    print(text[:2000])
    print("\n... full report -> data/metadata/data_audit_report.md")
