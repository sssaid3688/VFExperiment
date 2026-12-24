"""Linux completion events, never device/file polling. System Python 3.9 entry."""
import ctypes
import json
import os
from pathlib import Path
import select


def await_file(path,json_document=False):
    """Wait for creation/atomic rename using inotify, including future parents."""
    path=Path(path)
    libc=ctypes.CDLL(None,use_errno=True)
    libc.inotify_init1.argtypes=[ctypes.c_int];libc.inotify_init1.restype=ctypes.c_int
    libc.inotify_add_watch.argtypes=[ctypes.c_int,ctypes.c_char_p,ctypes.c_uint32]
    def ready():
        if not path.is_file():return False
        if json_document:
            try:json.loads(path.read_text())
            except (ValueError,OSError):return False
        return True
    while not ready():
        parent=path.parent
        while not parent.is_dir():parent=parent.parent
        fd=libc.inotify_init1(os.O_CLOEXEC)
        if fd<0:raise OSError(ctypes.get_errno(),'inotify_init1')
        try:
            # CREATE, MOVED_TO, CLOSE_WRITE, DELETE_SELF, MOVE_SELF.
            if libc.inotify_add_watch(fd,os.fsencode(parent),0x100|0x80|0x8|0x400|0x800)<0:
                raise OSError(ctypes.get_errno(),'inotify_add_watch')
            if ready():return
            select.select([fd],[],[])
            os.read(fd,65536)
        finally:os.close(fd)


def process_identity(pid):
    proc=Path('/proc')/str(pid)
    return {'start_ticks':proc.joinpath('stat').read_text().rsplit(')',1)[1].split()[19],
            'argv':proc.joinpath('cmdline').read_bytes().decode().rstrip('\0').split('\0')}


def wait_process(expected,terminal):
    terminal=Path(terminal)
    if not hasattr(os,'pidfd_open'):raise RuntimeError('run completion controller with Linux system Python providing pidfd_open')
    try:fd=os.pidfd_open(expected['pid'])
    except ProcessLookupError:
        if not terminal.is_file():raise RuntimeError('process exited without terminal evidence')
        return
    try:
        try:actual=process_identity(expected['pid'])
        except FileNotFoundError:
            if not terminal.is_file():raise RuntimeError('process vanished without terminal evidence')
            return
        if actual!={k:expected[k] for k in ('start_ticks','argv')}:
            if not terminal.is_file():raise RuntimeError('completion process identity changed')
            return
        select.select([fd],[],[])
    finally:os.close(fd)
    if not terminal.is_file():raise RuntimeError('completed process omitted terminal evidence')
