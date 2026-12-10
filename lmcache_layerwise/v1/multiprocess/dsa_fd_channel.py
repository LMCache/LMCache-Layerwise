# SPDX-License-Identifier: Apache-2.0
"""Out-of-band delivery of gdrdrv_xproc export fds to the LMCache server.

Adapted from LMCache's ``lmcache/v1/platform/fd_channel.py`` so that
LMCache-Layerwise works with LMCache f7a4efb (10-30) and migrates cleanly
to upstream ``FdChannelServer`` later.
"""

# Future
from __future__ import annotations

# Standard
from types import TracebackType
import errno
import os
import socket
import sys
import threading

# First Party
from lmcache.logging import init_logger

logger = init_logger(__name__)

_FD_CHANNEL_DIR = "/dev/shm"
_EXPORT_ID_BYTES = 16
_ACK = b"\x01"


def _remove_stale_socket(path: str) -> None:
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    try:
        probe.connect(path)
    except FileNotFoundError:
        return
    except ConnectionRefusedError:
        os.unlink(path)
        return
    finally:
        probe.close()
    raise OSError(errno.EADDRINUSE, f"another process serves the fd channel {path}")


class DsaFdChannelServer:
    """Server side of the DSA export fd channel."""

    def __init__(self, path: str) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._fds: dict[bytes, tuple[int, socket.socket]] = {}
        self._connections: set[socket.socket] = set()
        self._closed = False

        _remove_stale_socket(path)
        self._listener = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        try:
            self._listener.bind(path)
            os.chmod(path, 0o600)
            self._listener.listen()
        except OSError:
            self._listener.close()
            raise
        self._accept_thread = threading.Thread(
            target=self._accept_loop,
            name="lmcache-layerwise-dsa-fd-channel",
            daemon=True,
        )
        self._accept_thread.start()
        logger.info("LMCache-Layerwise DSA fd channel listening on %s", path)

    @property
    def path(self) -> str:
        return self._path

    def take(self, export_id: bytes) -> int:
        with self._lock:
            entry = self._fds.pop(export_id, None)
        if entry is None:
            raise RuntimeError(
                f"No fd was delivered for export id {export_id.hex()} on the "
                f"DSA fd channel {self._path}"
            )
        return entry[0]

    def pending_count(self) -> int:
        with self._lock:
            return len(self._fds)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            connections = list(self._connections)
            self._connections.clear()
            pending: list[int] = []
            for fd, _owner in self._fds.values():
                pending.append(fd)
            self._fds.clear()
        for sock in (self._listener, *connections):
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                logger.debug("DSA fd channel socket already shut down", exc_info=True)
        self._accept_thread.join()
        self._listener.close()
        for fd in pending:
            os.close(fd)
        try:
            os.unlink(self._path)
        except FileNotFoundError:
            pass

    def _accept_loop(self) -> None:
        while True:
            try:
                conn, _ = self._listener.accept()
            except OSError:
                with self._lock:
                    if self._closed:
                        return
                logger.exception("DSA fd channel on %s stopped accepting", self._path)
                return
            with self._lock:
                if self._closed:
                    conn.close()
                    return
                self._connections.add(conn)
            threading.Thread(
                target=self._serve_connection,
                args=(conn,),
                name="lmcache-layerwise-dsa-fd-conn",
                daemon=True,
            ).start()

    def _serve_connection(self, conn: socket.socket) -> None:
        try:
            while self._receive_one(conn):
                pass
        except OSError:
            logger.warning("DSA fd channel connection failed", exc_info=True)
        finally:
            with self._lock:
                self._connections.discard(conn)
                dropped: list[bytes] = []
                for export_id, (_fd, owner) in self._fds.items():
                    if owner is conn:
                        dropped.append(export_id)
                fds: list[int] = []
                for export_id in dropped:
                    fds.append(self._fds.pop(export_id)[0])
            for fd in fds:
                os.close(fd)
            if fds:
                logger.debug(
                    "Closed %d unclaimed fds of a closed DSA fd channel connection",
                    len(fds),
                )
            conn.close()

    def _receive_one(self, conn: socket.socket) -> bool:
        export_id, fds, flags, _ = socket.recv_fds(conn, _EXPORT_ID_BYTES + 1, 1)
        if not export_id and not fds:
            return False
        if (
            len(export_id) != _EXPORT_ID_BYTES
            or len(fds) != 1
            or flags & (socket.MSG_CTRUNC | socket.MSG_TRUNC)
        ):
            for fd in fds:
                os.close(fd)
            logger.warning(
                "Dropping DSA fd channel connection after malformed message "
                "(%d payload bytes, %d fds, flags 0x%x)",
                len(export_id),
                len(fds),
                flags,
            )
            return False
        with self._lock:
            replaced = self._fds.get(export_id)
            self._fds[export_id] = (fds[0], conn)
        if replaced is not None:
            os.close(replaced[0])
        conn.sendall(_ACK)
        return True


class DsaFdChannelClient:
    """Worker side of the DSA export fd channel."""

    def __init__(self, path: str, timeout: float) -> None:
        if not is_dsa_fd_channel_supported():
            raise RuntimeError(
                "DSA export fd channel requires Linux AF_UNIX SOCK_SEQPACKET "
                "and shared /dev/shm."
            )
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self._sock.settimeout(timeout)
        try:
            self._sock.connect(path)
        except OSError as exc:
            self._sock.close()
            raise ConnectionError(
                f"Cannot reach LMCache-Layerwise DSA fd channel at {path}: "
                f"{exc}. Both containers must share /dev/shm (--ipc host)."
            ) from exc

    def send(self, export_id: bytes, fd: int) -> None:
        if len(export_id) != _EXPORT_ID_BYTES:
            raise ValueError(f"export id must be {_EXPORT_ID_BYTES} bytes")
        try:
            socket.send_fds(self._sock, [export_id], [fd])
            ack = self._sock.recv(len(_ACK))
        except OSError as exc:
            raise ConnectionError(f"DSA fd channel delivery failed: {exc}") from exc
        if ack != _ACK:
            raise ConnectionError("DSA fd channel closed before acknowledging an fd")

    def close(self) -> None:
        self._sock.close()

    def __enter__(self) -> DsaFdChannelClient:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


def is_dsa_fd_channel_supported() -> bool:
    return sys.platform.startswith("linux")


def dsa_fd_channel_path(port: int) -> str:
    if port > 0:
        filename = f"lmcache_layerwise_dsa_{port}.sock"
    else:
        filename = f"lmcache_layerwise_dsa_pid{os.getpid()}.sock"
    return os.path.join(_FD_CHANNEL_DIR, filename)


FdChannelServer = DsaFdChannelServer
FdChannelClient = DsaFdChannelClient
