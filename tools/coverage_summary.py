"""Write the coverage summary (numbers only, see src/coverage.py) for a kept job folder.

    python tools/coverage_summary.py JOB_FOLDER [--exclusions FILE] [-o OUT.json]

JOB_FOLDER is a folder inside the work directory (temp/<name>_<fingerprint>). Nothing is processed and the video is not
needed: the summary is counted from the job's mask caches. Default output: logs/coverage_<fingerprint>_<run id>.json."""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.coverage import job_coverage  # noqa: E402
from src.exclusions import load_exclusions  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job_folder")
    ap.add_argument("--exclusions", help="apply this exclusions file (as the job did when it was rendered with it)")
    ap.add_argument("-o", "--output")
    a = ap.parse_args(argv)
    doc = job_coverage(a.job_folder, load_exclusions(a.exclusions) if a.exclusions else None)
    out = a.output or os.path.join(ROOT, "logs", f"coverage_{doc.get('fingerprint')}_{doc.get('run_id')}.json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
