"""Read single files out of the large CO3D zip parts over HTTP (range requests), standard library only.

A CO3D category is split into ~20 GB zip parts. Instead of downloading them, `list_members` reads only the zip
directory at the end of a part, and `fetch_member` downloads the bytes of one file inside it. (Not part of the authors'
code.)
"""
import http.client
import io
import struct
import threading
import time
import urllib.parse
import zipfile
import zlib

LOCAL_HEADER = struct.Struct('<4s5H3L2H')  # zip local file header, 30 bytes


_local = threading.local()  # one keep-alive connection per thread and host


def _get(url, headers=None, method='GET', retries=6, timeout=120):
    parts = urllib.parse.urlsplit(url)
    for attempt in range(retries):
        try:
            conns = getattr(_local, 'conns', None)
            if conns is None:
                conns = _local.conns = {}
            conn = conns.get(parts.netloc)
            if conn is None:
                conn = conns[parts.netloc] = http.client.HTTPSConnection(parts.netloc, timeout=timeout)
            conn.request(method, parts.path, headers=headers or {})
            resp = conn.getresponse()
            body = resp.read()
            if resp.status not in (200, 206):
                raise IOError(f'HTTP {resp.status} for {url}')
            return resp.headers, body
        except Exception:
            _local.conns.pop(parts.netloc, None)  # reconnect on the next attempt
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)


class HttpRangeFile(io.RawIOBase):
    """Read-only seekable file backed by HTTP range requests (1 MB blocks, small cache)."""

    def __init__(self, url, block=1 << 20):
        self.url, self.block, self.pos, self.cache = url, block, 0, {}
        self.size = int(_get(url, method='HEAD')[0]['Content-Length'])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.pos + offset if whence == 1 else self.size + offset
        return self.pos

    def _block(self, i):
        if i not in self.cache:
            a = i * self.block
            b = min(a + self.block, self.size) - 1
            self.cache[i] = _get(self.url, {'Range': f'bytes={a}-{b}'})[1]
            if len(self.cache) > 64:
                self.cache.pop(next(iter(self.cache)))
        return self.cache[i]

    def read(self, n=-1):
        n = self.size - self.pos if n < 0 else min(n, self.size - self.pos)
        out = []
        while n > 0:
            i, o = divmod(self.pos, self.block)
            chunk = self._block(i)[o:o + n]
            out.append(chunk)
            self.pos += len(chunk)
            n -= len(chunk)
        return b''.join(out)

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def list_members(url, keep=('/images/', '/masks/')):
    """[(name, header_offset, compressed_size, compress_type)] of the members of the zip at `url` whose name contains
    one of `keep`."""
    with zipfile.ZipFile(HttpRangeFile(url)) as z:
        return [(i.filename, i.header_offset, i.compress_size, i.compress_type)
                for i in z.infolist() if any(k in i.filename for k in keep) and not i.filename.endswith('/')]


def fetch_member(url, entry):
    """Bytes of one zip member, from its (name, header_offset, compressed_size, compress_type) entry."""
    name, offset, csize, ctype = entry
    slack = 1024  # room for the name and the extra field of the local header
    length = 30 + len(name.encode('utf-8')) + slack + csize
    buf = _get(url, {'Range': f'bytes={offset}-{offset + length - 1}'})[1]
    sig, _, _, _, _, _, _, _, _, name_len, extra_len = LOCAL_HEADER.unpack(buf[:30])
    assert sig == b'PK\x03\x04', f'bad local header for {name}'
    start = 30 + name_len + extra_len
    data = buf[start:start + csize]
    assert len(data) == csize, f'short read for {name}'
    return data if ctype == 0 else zlib.decompress(data, -15)
