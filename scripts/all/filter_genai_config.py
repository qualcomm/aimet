# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause

"""Keep only some models' documents of a GenAI Lab multi-document config.

Used by the GenAI scorecard for the ``models`` dispatch input:

    python scripts/all/filter_genai_config.py <in.yaml> <out.yaml> <models>

``models`` is ``all`` or a comma-separated list of model names. A model's name
is the last part of its ``model_id``, in any case, so
``meta-llama/Llama-3.2-1B-Instruct`` is ``llama-3.2-1b-instruct``. A name that
matches no document fails, listing the config's models. Empty documents are
dropped.
"""

import sys

import yaml


def model_name(doc):
    """The name ``models`` matches: the last part of ``model_id``, lowercased."""
    model_id = str((doc.get("model") or {}).get("model_id", ""))
    return model_id.rstrip("/").rsplit("/", 1)[-1].lower()


def select(docs, models):
    """Return the documents whose model is listed in ``models``; ``all`` keeps every one."""
    docs = [doc for doc in docs if doc is not None]
    if models.strip().lower() == "all":
        return docs
    wanted = {name.strip().lower() for name in models.split(",") if name.strip()}
    if not wanted:
        raise ValueError("models is empty; pass 'all' or a list of model names")
    available = {model_name(doc) for doc in docs}
    unknown = wanted - available
    if unknown:
        raise ValueError(
            f"models {sorted(unknown)} aren't in this config; "
            f"its models are {sorted(available)}"
        )
    return [doc for doc in docs if model_name(doc) in wanted]


def main(argv):
    if len(argv) != 4:
        sys.exit(f"Usage: {argv[0]} <in.yaml> <out.yaml> <models>")
    src, dst, models = argv[1:]
    with open(src) as f:
        docs = list(yaml.safe_load_all(f))
    try:
        selected = select(docs, models)
    except ValueError as e:
        sys.exit(f"Error: {src}: {e}")
    with open(dst, "w") as f:
        yaml.safe_dump_all(selected, f, sort_keys=False)
    print(f"Selected {len(selected)} of {len(docs)} documents from {src} into {dst}")


if __name__ == "__main__":
    main(sys.argv)
