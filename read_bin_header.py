import argparse
import struct
import sys
import os
try:
    import numpy as np
except Exception:
    np = None

def bin_header(path):
    with open(path, 'rb') as f:
        data = f.read(8)
        if len(data) < 8:
            print("File is too short")
            return
        nb, d = struct.unpack('<II', data)
        print(nb)
        print(d)

def first_uint32(path):
    with open(path, 'rb') as f:
        data = f.read(4)
        if len(data) < 4:
            print("File is too short")
            return
        val, = struct.unpack('<I', data)
        print(val)

def bvecs_to_bin(in_path, out_path, chunk_records):
    with open(in_path, 'rb') as fin:
        dim_bytes = fin.read(4)
        if len(dim_bytes) < 4:
            raise RuntimeError("invalid input")
        dim, = struct.unpack('<I', dim_bytes)
        per_rec = 4 + dim
        total_size = os.path.getsize(in_path)
        if total_size % per_rec != 0:
            raise RuntimeError("file size not aligned")
        n = total_size // per_rec
        with open(out_path, 'wb') as fout:
            fout.write(struct.pack('<II', n, dim))
            fin.seek(0)
            remaining = total_size
            chunk_bytes_target = per_rec * max(1, int(chunk_records))
            while remaining > 0:
                chunk_bytes = min(remaining, chunk_bytes_target)
                buf = fin.read(chunk_bytes)
                if not buf:
                    break
                recs = len(buf) // per_rec
                if recs == 0:
                    break
                if np is not None:
                    arr = np.frombuffer(buf, dtype=np.uint8)
                    arr = arr[:recs * per_rec].reshape(recs, per_rec)
                    vecs = arr[:, 4:]
                    fout.write(vecs.tobytes())
                else:
                    mv = memoryview(buf)
                    out = bytearray(dim * recs)
                    for i in range(recs):
                        s = i * per_rec + 4
                        out[i * dim:(i + 1) * dim] = mv[s:s + dim]
                    fout.write(out)
                remaining -= recs * per_rec

def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest='cmd', required=True)

    p1 = subparsers.add_parser('bin_header')
    p1.add_argument('path')

    p2 = subparsers.add_parser('first_uint32')
    p2.add_argument('path')

    p3 = subparsers.add_parser('bvecs_to_bin')
    p3.add_argument('in_path')
    p3.add_argument('out_path')
    p3.add_argument('--chunk_records', type=int, default=1000000)

    args = parser.parse_args()
    if args.cmd == 'bin_header':
        bin_header(args.path)
    elif args.cmd == 'first_uint32':
        first_uint32(args.path)
    elif args.cmd == 'bvecs_to_bin':
        bvecs_to_bin(args.in_path, args.out_path, args.chunk_records)

if __name__ == '__main__':
    main()