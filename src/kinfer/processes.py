"""Track only a launched process tree, including children that later detach."""
import os
from pathlib import Path
import threading


def process_table():
    table = {}
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():
            continue
        try:
            fields = (path / 'stat').read_text().rsplit(')', 1)[1].split()
            table[int(path.name)] = (int(fields[1]), int(fields[19]), fields[0])
        except (OSError, IndexError, ValueError):
            pass
    return table


class OwnedProcesses:
    def __init__(self, pid):
        self.owned = {}
        self.lock = threading.Lock()
        table = process_table()
        if pid in table:
            self.owned[pid] = table[pid][1]

    def refresh(self):
        with self.lock:
            table = process_table()
            live = {pid for pid, start in self.owned.items()
                    if pid in table and table[pid][1] == start}
            while True:
                children = {pid for pid, (parent, _, _) in table.items() if parent in live} - live
                if not children:
                    break
                live.update(children)
            self.owned.update({pid: table[pid][1] for pid in live})

    def kill(self, sig):
        self.refresh()
        with self.lock:
            table = process_table()
            for pid, start in self.owned.items():
                if pid in table and table[pid][1] == start and table[pid][2] != 'Z':
                    try:
                        os.kill(pid, sig)
                    except ProcessLookupError:
                        pass
