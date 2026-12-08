"""camera.py and webgui.py used to be two near-identical copies of the pipeline.
They are now one program: this file just starts webgui.py, so every fix lives in
one place and old commands/scripts that run `python camera.py` keep working.

    python camera.py            # same as: python webgui.py
    python camera.py --no-web   # detection + NetworkTables only, no dashboard

See `python webgui.py --help` for all options.
"""
from webgui import main

if __name__ == "__main__":
    main()
