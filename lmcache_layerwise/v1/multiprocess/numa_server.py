# SPDX-License-Identifier: Apache-2.0
"""Lightweight CLI launcher for `lmcache server` with NUMA-aware multi-L1 hooks."""

# Future
from __future__ import annotations

# Standard
import sys

# First Party
from lmcache_layerwise.v1.multiprocess.numa_l1 import install_numa_l1_hooks


def main() -> int:
    install_numa_l1_hooks()

    # First Party
    from lmcache.cli.main import main as lmcache_cli_main

    sys.argv = ["lmcache"] + sys.argv[1:]
    result = lmcache_cli_main()
    if isinstance(result, int):
        return result
    return 0


if __name__ == "__main__":
    sys.exit(main())
