import sys

from sfor_cl.cli import main

raise SystemExit(main(["report", *sys.argv[1:]]))
