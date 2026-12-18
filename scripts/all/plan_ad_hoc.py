# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""Plan a GenAI scorecard ad_hoc run: the dispatched config, one job per framework.

    AD_HOC_CONFIG_B64=<base64 config> python scripts/all/plan_ad_hoc.py \\
        --out-dir <dir> [--variants both|torch|onnx]

The config, every document of it, runs as given in one job per framework in
--variants. It comes through the environment because it is free text from the
dispatch form.

Writes <out-dir>/<item id>.yaml for each item, the config its job runs. Under
GitHub Actions, also writes the outputs count and matrix, and the plan as the
job summary.
"""

import argparse
import base64
import binascii
import os
import sys

import scorecard_ci


def plan(config_b64, variants="both"):
    """One item per framework in ``variants``, each running the decoded config."""
    if not config_b64.strip():
        raise ValueError("run mode ad_hoc needs a base64-encoded config")
    try:
        text = base64.b64decode("".join(config_b64.split()), validate=True).decode()
    except (binascii.Error, UnicodeDecodeError) as e:
        raise ValueError(f"the ad_hoc config is not valid base64 of UTF-8 text: {e}")
    if not text.strip():
        raise ValueError("the decoded ad_hoc config is empty")
    # The only job of its variant, so no item_id: its artifact keeps the
    # test-data-<variant>-<run_id> name that python -m GenAILab --online downloads
    return [
        {"id": f"{fw}.ad_hoc", "variant": fw, "item_id": "", "text": text}
        for fw in scorecard_ci.frameworks(variants)
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--variants", default="both")
    args = parser.parse_args(argv)

    try:
        items = plan(os.environ.get("AD_HOC_CONFIG_B64", ""), args.variants)
    except ValueError as e:
        sys.exit(f"Error: {e}")
    scorecard_ci.write_item_configs(items, args.out_dir)

    report = [
        f"### ad_hoc plan ({len(items)} jobs)",
        "",
        f"`variants={args.variants}`",
        "",
        "| Job | Framework |",
        "|---|---|",
    ]
    report += [f"| `{i['id']}` | {i['variant']} |" for i in items]
    text = "\n".join(report)
    print(text)
    scorecard_ci.github_outputs(count=len(items), matrix=scorecard_ci.matrix(items))
    scorecard_ci.step_summary(text)


if __name__ == "__main__":
    main()
