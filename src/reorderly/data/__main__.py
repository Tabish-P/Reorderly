"""Enable running the data pipeline via `python -m reorderly.data`."""

from reorderly.data.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
