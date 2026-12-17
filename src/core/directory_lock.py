"""One service per storage directory, across desktop/server launches."""
import os


class DirectoryLock:
    def __init__(self, folder):
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / '.engine.lock'
        self.file = None

    def acquire(self):
        self.file = self.path.open('a+b')
        try:
            if os.fstat(self.file.fileno()).st_size == 0:
                self.file.write(b'0')
                self.file.flush()
            self.file.seek(0)
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.file.close()
            self.file = None
            raise RuntimeError('Движок с этим каталогом данных уже запущен.') from None

    def release(self):
        if self.file:
            self.file.close()
            self.file = None
