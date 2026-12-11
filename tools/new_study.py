"""Create a new study folder from studies/_template.

    uv run python tools/new_study.py momentum-reversal --question "Does 1-month reversal add IC?"
    uv run python tools/new_study.py alpha158-ablation --question "..." \
        --from studies/baseline-lgbm-alpha158/configs/csi300.yaml --variant baseline
"""

import argparse
import shutil
import sys
from datetime import date

import qlab


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("slug", help="kebab-case study name, e.g. learn-returns-and-risk")
    ap.add_argument("--question", required=True, help="the question this study answers")
    ap.add_argument("--title", help="one-line title (default: from slug)")
    ap.add_argument("--from", dest="src", help="existing config to copy as the first attempt")
    ap.add_argument("--variant", default="baseline", help="name of the copied config's variant")
    args = ap.parse_args()

    slug = qlab.check_slug(args.slug)
    qlab.check_slug(args.variant)
    dest = qlab.STUDIES_DIR / slug
    if dest.exists():
        print(f"{dest.relative_to(qlab.ROOT)} already exists.", file=sys.stderr)
        return 1

    title = args.title or slug.replace("-", " ").capitalize()
    text = (qlab.STUDIES_DIR / "_template" / "README.md").read_text(encoding="utf-8")
    text = (
        text.replace('title: "One-line title"', f'title: "{title}"')
        .replace("# One-line title", f"# {title}")
        .replace(
            'question: "What exactly are we trying to find out?"', f'question: "{args.question}"'
        )
        .replace("started: YYYY-MM-DD", f"started: {date.today().isoformat()}")
        .replace("| `baseline` |", f"| `{args.variant}` |")
    )
    dest.mkdir(parents=True)
    with open(dest / "README.md", "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    if args.src:
        (dest / "configs").mkdir()
        shutil.copyfile(args.src, dest / "configs" / f"{args.variant}.yaml")
    print(f"created studies/{slug}/" + (f" with configs/{args.variant}.yaml" if args.src else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
