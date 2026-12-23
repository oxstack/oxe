"""Small-matrix FQSV2562+ reference fitter and exact greedy oracle."""
import argparse
import hashlib
import json
import math
import random
import struct
import time

HEADER = struct.Struct('<9sIII32s')


def pack(width, exact, rank):
    if not (8 <= exact <= 16 and 256 <= rank <= 384 and exact+rank <= width <= 4096):
        raise ValueError('invalid geometry')
    data = struct.pack('<9sIII', b'FQSV2562+', width, exact, rank)
    return data + hashlib.sha256(data).digest()


def unpack(raw):
    if len(raw) != HEADER.size:
        raise ValueError('invalid header size')
    _, width, exact, rank, _ = HEADER.unpack(raw)
    if pack(width, exact, rank) != raw:
        raise ValueError('invalid header')
    return width, exact, rank


def fp(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


def checked(row, width):
    if len(row) != width or any(not math.isfinite(x) or abs(x) > 1e12 for x in row):
        raise ValueError('invalid vector')
    return list(map(fp, row))


def dot(a, b):
    return math.fsum(map(float.__mul__, a, b))


def sparse(x):
    return [(i, v) for i, v in enumerate(x) if v]


def project(basis, row):
    return [math.fsum(v*row[i] for i, v in axis) for axis in basis]


def subtract(row, basis, coords):
    result = row.copy()
    for axis, value in zip(basis, coords):
        if value:
            for i, v in axis:
                result[i] -= value*v
    return result


def gram(rows):
    n = len(rows[0])
    g = [[0.]*n for _ in range(n)]
    for row in rows:
        items = sparse(row)
        for i, x in items:
            for j, y in items:
                g[i][j] += x*y
    return g


def eigen(matrix):
    """Cyclic Jacobi for symmetric matrices. Eigenvectors returned as rows."""
    a = [r.copy() for r in matrix]
    n = len(a)
    vectors = [[float(i == j) for i in range(n)] for j in range(n)]
    eps = max(map(math.fabs, (a[i][i] for i in range(n))))*1e-14
    for _ in range(64):
        changed = False
        for i in range(n):
            for j in range(i+1, n):
                if abs(a[i][j]) <= eps:
                    continue
                changed = True
                tau = (a[j][j]-a[i][i])/(2*a[i][j])
                t = math.copysign(1., tau)/(abs(tau)+math.hypot(1., tau))
                c = 1/math.hypot(1., t)
                s = t*c
                a[i][i] -= t*a[i][j]
                a[j][j] += t*a[i][j]
                a[i][j] = a[j][i] = 0.
                for k in range(n):
                    if k != i and k != j:
                        x, y = a[i][k], a[j][k]
                        a[i][k] = a[k][i] = c*x-s*y
                        a[j][k] = a[k][j] = s*x+c*y
                    x, y = vectors[i][k], vectors[j][k]
                    vectors[i][k], vectors[j][k] = c*x-s*y, s*x+c*y
        if not changed:
            return sorted(zip((a[i][i] for i in range(n)), vectors),
                          key=lambda p: -p[0])
    raise ArithmeticError('Jacobi did not converge')


def rotate(values, exact):
    """Orthogonal Walsh blocks (256+128 at rank 384)."""
    result = values.copy()
    start = exact
    while start < len(values):
        size = 1 << ((len(values)-start).bit_length()-1)
        step = 1
        while step < size:
            for i in range(start, start+size, 2*step):
                for j in range(i, i+step):
                    x, y = result[j], result[j+step]
                    result[j], result[j+step] = x+y, x-y
            step *= 2
        for i in range(start, start+size):
            result[i] /= math.sqrt(size)
        start += size
    return result


def quantize(values, exact):
    """Keep the exact prefix in FP32 and emulate per-row symmetric int8."""
    scale = max(max(map(abs, values[exact:]))/127, 1e-30)
    return values[:exact] + [round(x/scale)*scale for x in values[exact:]]


def fit(weights, hidden, exact=8, rank=256):
    if not weights:
        raise ValueError('empty weights')
    n = len(weights[0])
    pack(n, exact, rank)
    w = [checked(row, n) for row in weights]
    h = [checked(row, n) for row in hidden]
    if not h:
        raise ValueError('empty calibration')
    modes = eigen(gram(w))
    basis = [sparse(v) for _, v in modes[:exact]]

    def residual(row):
        return subtract(row, basis, project(basis, row))

    mean = [math.fsum(col)/len(w) for col in zip(*w)]
    centered = [residual([x-y for x, y in zip(row, mean)]) for row in w]
    cov = eigen(gram([residual(row) for row in h]))
    axes = [(math.sqrt(max(0., val)/len(h)), sparse(v)) for val, v in cov]

    directions = [v for _, v in axes]

    def root(row):
        return subtract([0.]*n, directions,
                        [-scale*x for (scale, _), x in zip(axes, project(directions, row))])

    weighted = eigen(gram([root(row) for row in centered]))
    # Complete singular calibration spans with unweighted right singular modes.
    for row in [root(v) for _, v in weighted] + [v for _, v in modes]:
        if len(basis) == exact+rank:
            break
        v = residual(residual(row))
        length = math.hypot(*v)
        if length > 1e-10:
            basis.append(sparse([x/length for x in v]))
    return Head(w, basis, exact)


class Head:
    def __init__(self, weights, basis, exact):
        self.w = weights
        self.n = len(weights[0])
        self.b = [[(i, fp(x)) for i, x in axis] for axis in basis]
        self.exact = exact
        self.rows = []
        for w in weights:
            a = list(map(fp, project(self.b, w)))
            codes = quantize(rotate(a, exact), exact)
            tail = subtract(w, self.b, rotate(codes, exact))
            self.rows.append((codes, math.hypot(*tail),
                              math.hypot(*project(self.b, tail)), math.hypot(*w)))

    def bounds(self, h):
        z = project(self.b, h)
        tail = math.hypot(*subtract(h, self.b, z))
        hidden = math.hypot(*h)
        length = math.hypot(*z)
        rotated = rotate(z, self.exact)
        for a, r, leak, norm in self.rows:
            score = dot(a, rotated)
            margin = 8*self.n*2**-24*hidden*norm + 1e-35*self.n
            yield score, score + tail*r + length*leak + margin

    def greedy(self, query):
        h = checked(query, self.n)
        bounds = list(self.bounds(h))
        best = max(range(len(bounds)), key=lambda i: bounds[i][0])
        value = fp(dot(self.w[best], h))
        selected = {best}
        for i, (_, upper) in enumerate(bounds):
            if i == best or upper < value:
                continue
            selected.add(i)
            score = fp(dot(self.w[i], h))
            if score > value or (score == value and i < best):
                best, value = i, score
        return best, selected


def fixture(rank=256, exact=8):
    n = rank+exact+8
    w, h = [], []
    for i in range(n):
        row = [0.]*n
        row[i] = math.sqrt(337) if i == 255 else (2. if i < exact-1 else 1.)
        w.extend([row, [-x for x in row]])
        activation = [0.]*n
        activation[i] = .05 if exact <= i < exact+8 else 1.
        h.append(activation)
    return w, h


def energy(h, basis):
    total = sum(dot(x, x) for x in h)
    return 0.0 if total == 0 else sum(math.hypot(*project(basis, x))**2 for x in h)/total


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=argparse.FileType('r'), help='JSON with weights and hidden rows')
    p.add_argument('--rank', type=int, default=256)
    p.add_argument('--exact', type=int, default=8)
    args = p.parse_args()
    begin = time.monotonic()
    if args.input:
        with args.input as handle:
            data = json.load(handle)
        w, h = data['weights'], data['hidden']
    else:
        w, h = fixture(args.rank, args.exact)
    head = fit(w, h, args.exact, args.rank)
    h = [checked(x, head.n) for x in h]
    before = [sparse(v) for _, v in eigen(gram(head.w))[:len(head.b)]]
    rng = random.Random(2562)
    baseline = Head(head.w, before, args.exact)
    counts = [0, 0]
    for _ in range(32):
        q = checked([rng.gauss(0, 1) for _ in range(head.n)], head.n)
        target = max(range(len(w)), key=lambda i: fp(dot(head.w[i], q)))
        for i, model in enumerate([baseline, head]):
            winner, selected = model.greedy(q)
            if winner != target:
                raise ArithmeticError('false omission')
            counts[i] += len(selected)
    print(json.dumps(dict(width=head.n, vocab=len(w), before=energy(h, before),
                          after=energy(h, head.b), selected=counts, total=len(w)*32,
                          seconds=time.monotonic()-begin)))


if __name__ == '__main__':
    main()
