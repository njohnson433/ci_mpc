"""Run a DAIRLab procman script headless the way their GUI sheriff does (piped into the pa-exact container).

Their `bot-procman-sheriff -l -n <pmd> <script>` cannot launch anything: the headless sheriff sends orders to the
deputy only every 1 s, but start_experiment_no_logs finishes in ~50 ms and the sheriff then exits ("exit") or
demotes itself to observer ("observe") before the first order. The GUI sheriff (their normal use) stays in charge.
This driver is libbot2's own main() headless branch (same Sheriff, config loader, spawned local deputy, script
execution) with one change: after the script it keeps sending orders, like the GUI. Their .pmd and script are
used unmodified. SIGINT/SIGTERM stop the sheriff and its deputy (the deputy then stops all commands).

usage (inside the container, cwd = dairlib root):  python3 - <pmd> <script>   (file on stdin)
"""
import signal
import sys
import traceback

from gi.repository import GLib
from lcm import LCM

import bot_procman.sheriff_config as sheriff_config
from bot_procman.sheriff_gtk.sheriff_gtk import SheriffHeadless

pmd, script_name = sys.argv[1], sys.argv[2]
cfg = sheriff_config.config_from_filename(pmd)
lc = LCM()


def handle(*_):
    try:
        lc.handle()
    except Exception:
        traceback.print_exc()
    return True


GLib.io_add_watch(lc, GLib.IOCondition.IN, handle)
# any action other than "exit"/"observe" = keep sending orders after the script (GUI behaviour)
h = SheriffHeadless(lc, cfg, True, script_name, "keep_running")
_orig_run = h.run


def _quit(*_):
    if h.mainloop is not None:
        h.mainloop.quit()


def run():
    # SheriffHeadless.run installs handlers that reference an undefined global `mainloop` (NameError);
    # re-install working ones once its main loop exists.
    GLib.timeout_add(100, lambda: [signal.signal(s, _quit) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)]
                     and False)
    return _orig_run()


sys.stdout.reconfigure(line_buffering=True)
sys.exit(run())
