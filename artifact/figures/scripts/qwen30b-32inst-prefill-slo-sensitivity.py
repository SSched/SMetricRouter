#!/usr/bin/env python3
"""SLO sensitivity of the prefill-only Qwen3-30B-A3B result (companion of Fig. 23).

32 prefill instances, PD disaggregation, fully provisioned global tier: the
rate ladder of Fig. 21(a), re-read at every SLO point.  Peak prefill TPS
within SLO against (a) the TTFT per-token budget and (b) the TTFT fixed budget, each moved
alone with the other held at its reported value (62.5 ms per 1K prompt
tokens, 1 s).  Every request emits one output token, so the SLO has no TPOT
term and the figure has no TPOT row.  Layout and style live in
slo_sensitivity.py.
"""

from pathlib import Path

import tools as T

import slo_sensitivity as SS


def main() -> None:
    script_path = Path(__file__).resolve()
    SS.render(
        csv_path=T.data_dir() / f"{script_path.stem}.csv",
        setup="po",
        ylabel="Peak TPS (k)",
        ylim=(130, 330),  # clipped to the data; the axis has no zero
        yticks=[150, 200, 250, 300],
        output_stem=T.out_dir() / script_path.stem,
    )


if __name__ == "__main__":
    main()
