#!/usr/bin/env python3
"""Policy identity for the -v3 evaluation figures (Fig. 14-25).

One place decides which policies appear, in which order, under which label,
and with which line/bar style, so a policy looks the same in the rate ladder,
the capacity sweep, the load heatmaps and the latency CDFs.

Two lineups, because the prefill-only setup is not the same experiment:

  P/D (Fig. 14-21)   SSched, LMetric, CompanyY, llm-d (session),
                     llm-d (SLO), Preble, Load Balance
  Prefill-only       SSched, LMetric, Dynamo, CompanyY, llm-d (session),
      (Fig. 22-25)   llm-d (SLO), Preble

llm-d ships two routing profiles and both are drawn: "(session)" is its
session-affinity profile (session_load: one point for the instance that
served the session's previous request, plus up to one for idleness) and
"(SLO)" its predicted-latency profile (an online-trained TTFT predictor,
a prefix-affinity gate, an SLO-headroom tier filter, and least-headroom
packing; with TPOT prediction on under P/D).

"Load Balance" (the "linear" id) is the request-count balancer -- argmin
running + waiting requests, join-the-shortest-queue -- replacing the earlier
token balancer (argmin in-flight tokens).
Prefill-only has no load-balance-only arm -- it was never run there -- and
adds the prefill router of Dynamo, which is the other pure-load baseline.
SSched is a different mechanism on the two setups (a decode-contract filter
on P/D, a global-tier spill on prefill-only); they never appear in the same
figure, so they share one identity.

Each policy carries its own colour, marker AND dash pattern, so the seven
curves stay separable when the figure is printed in black and white.  SSched
is the only solid line, is drawn black and thicker, and sits on top.
"""

import tools as T

SYSTEM = "unified"

# (csv id, label) in the order figures must draw them.
PD_POLICIES = [
    (SYSTEM, T.system_label()),
    ("lmetric", "LMetric"),
    ("ali", T.company_label()),
    ("llmd", "llm-d (session)"),
    ("llmd_slo", "llm-d (SLO)"),
    ("preble", "Preble"),
    ("linear", "Load Balance"),
]

PO_POLICIES = [
    (SYSTEM, T.system_label()),
    ("lmetric", "LMetric"),
    ("dynamo", "Dynamo"),
    ("ali", T.company_label()),
    ("llmd", "llm-d (session)"),
    ("llmd_slo", "llm-d (SLO)"),
    ("preble", "Preble"),
]

LINE_STYLES = {
    SYSTEM: dict(color="#111111", marker="*", linestyle="-",
                 markerfacecolor="#CB4B16", markeredgecolor="#111111"),
    "lmetric": dict(color="#859900", marker="^", linestyle=(0, (5, 2)),
                    markerfacecolor="#859900", markeredgecolor="#859900"),
    "ali": dict(color="#DC322F", marker="D",
                linestyle=(0, (6, 1.6, 1, 1.6)),
                markerfacecolor="#DC322F", markeredgecolor="#DC322F"),
    "llmd": dict(color="#268BD2", marker="o", linestyle=(0, (1, 1.6)),
                 markerfacecolor="none", markeredgecolor="#268BD2"),
    "preble": dict(color="#6C71C4", marker="s", linestyle=(0, (3, 1, 1, 1)),
                   markerfacecolor="none", markeredgecolor="#6C71C4"),
    "linear": dict(color="#B58900", marker="v",
                   linestyle=(0, (4, 1, 1, 1, 1, 1)),
                   markerfacecolor="none", markeredgecolor="#B58900"),
    "dynamo": dict(color="#2AA198", marker="X", linestyle=(0, (2, 1.2)),
                   markerfacecolor="none", markeredgecolor="#2AA198"),
    # llm-d's predicted-latency (SLO-aware) profile.  Solarized magenta, the
    # one filled-plus marker, and the longest dash: with seven curves the
    # marker carries most of the black-and-white separation.
    "llmd_slo": dict(color="#D33682", marker="P", linestyle=(0, (8, 2)),
                     markerfacecolor="#D33682", markeredgecolor="#D33682"),
}


def policies(setup):
    """setup is "pd" or "po"."""
    return PO_POLICIES if setup == "po" else PD_POLICIES


def style(policy):
    return dict(LINE_STYLES[policy])


def emphasis(policy):
    """Multiplier on linewidth / markersize / zorder for the system's curve."""
    return 1.45 if policy == SYSTEM else 1.0
