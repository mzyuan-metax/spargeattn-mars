# Logging helper for the sparge attention front end.

import logging
import inspect
import os
import time
import sys

logger = logging.getLogger("MHA_UNIFIED")
logger.setLevel(logging.DEBUG)

if not logger.handlers:
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.DEBUG)
    # Fully controlled format (message only).
    formatter = logging.Formatter(fmt='%(message)s')
    ch.setFormatter(formatter)
    logger.addHandler(ch)
    for handler in logger.handlers:
        if handler.stream is not sys.stdout:
            handler.setStream(sys.stdout)

def mha_log(message="", level="DBG"):
    """Emit a log line as: [MHA][<level>] :<MM/DD/YY> <epoch>: <file>:<line> | <message>"""
    level_map = {"DBG": logger.debug, "INF": logger.info, "ERR": logger.error}
    log_func = level_map.get(level.upper(), logger.debug)

    # Caller info (skip this frame).
    stack = inspect.stack()
    caller = stack[1]
    filename = os.path.basename(caller.filename)
    lineno = caller.lineno

    timestamp = int(time.time())
    date_str = time.strftime("%m/%d/%y")

    log_func(f"[MHA][{level.upper()}] :{date_str} {timestamp}: {filename}:{lineno} | {message}")