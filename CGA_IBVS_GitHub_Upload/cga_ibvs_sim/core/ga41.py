"""Cl(4,1) 运算；正交基顺序为 e1、e2、e3、e+、e−。"""

from __future__ import annotations

import numpy as np

DIM = 5
NBLADE = 1 << DIM
METRIC = np.array([1.0, 1.0, 1.0, 1.0, -1.0])

_IDX = np.arange(DIM)


def _reorder_sign(mask_a: int, mask_b: int) -> float:
    a = [i for i in range(DIM) if (mask_a >> i) & 1]
    b = [i for i in range(DIM) if (mask_b >> i) & 1]
    swaps = 0
    for x in reversed(a):
        swaps += sum(1 for y in b if y < x)
    return -1.0 if (swaps % 2) else 1.0


def _contract_sign(common: int) -> float:
    s = 1.0
    for i in range(DIM):
        if (common >> i) & 1:
            s *= METRIC[i]
    return s


_GP_MASK = np.zeros((NBLADE, NBLADE), dtype=np.int64)
_GP_SIGN = np.zeros((NBLADE, NBLADE))
for _ma in range(NBLADE):
    for _mb in range(NBLADE):
        _GP_MASK[_ma, _mb] = _ma ^ _mb
        _GP_SIGN[_ma, _mb] = _reorder_sign(_ma, _mb) * _contract_sign(_ma & _mb)

_GRADE = np.array([bin(m).count("1") for m in range(NBLADE)])
_REV_SIGN = np.array([(-1.0) ** (g * (g - 1) // 2) for g in _GRADE])


def geometric(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = np.zeros(NBLADE)
    nz_a = np.flatnonzero(a)
    nz_b = np.flatnonzero(b)
    for ma in nz_a:
        ca = a[ma]
        for mb in nz_b:
            out[_GP_MASK[ma, mb]] += ca * b[mb] * _GP_SIGN[ma, mb]
    return out


def outer(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = np.zeros(NBLADE)
    for ma in np.flatnonzero(a):
        ca = a[ma]
        for mb in np.flatnonzero(b):
            if ma & mb:
                continue
            out[ma ^ mb] += ca * b[mb] * _GP_SIGN[ma, mb]
    return out


def wedge_all(*args: np.ndarray) -> np.ndarray:
    out = np.zeros(NBLADE)
    out[0] = 1.0
    for arg in args:
        out = outer(out, arg)
    return out


def reverse(a: np.ndarray) -> np.ndarray:
    return a * _REV_SIGN


def scalar_part(a: np.ndarray) -> float:
    return float(a[0])


def commutator(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return geometric(a, b) - geometric(b, a)


def basis_vector(i: int) -> np.ndarray:
    out = np.zeros(NBLADE)
    out[1 << i] = 1.0
    return out


E1, E2, E3, EP, EM = (basis_vector(i) for i in range(DIM))
EINF = EP + EM
E0 = 0.5 * (EM - EP)


def up(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    v = np.zeros(NBLADE)
    v[1 << 0], v[1 << 1], v[1 << 2] = x
    return v + 0.5 * float(x @ x) * EINF + E0


def cga_line(x1, x2) -> np.ndarray:
    return wedge_all(up(x1), up(x2), EINF)


def interpretation_plane(x1, x2) -> np.ndarray:
    return outer(E0, cga_line(x1, x2))


GRADE4_BASIS = [
    wedge_all(E0, E1, E2, E3),
    wedge_all(E0, E1, E2, EINF),
    wedge_all(E0, E1, E3, EINF),
    wedge_all(E0, E2, E3, EINF),
    wedge_all(E1, E2, E3, EINF),
]

GRAM = np.array(
    [[scalar_part(geometric(reverse(bk), bi)) for bi in GRADE4_BASIS]
     for bk in GRADE4_BASIS]
)
_GRAM_INV = np.linalg.inv(GRAM)


def grade4_coordinates(blade: np.ndarray) -> np.ndarray:
    """由 Gram 矩阵提取五个 4 阶系数。"""
    b = np.array([scalar_part(geometric(reverse(bk), blade)) for bk in GRADE4_BASIS])
    return _GRAM_INV @ b


PHI = np.array(
    [
        [0.0, 0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, -1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0],
    ]
)


TWIST_BASIS = [
    geometric(E1, EINF),
    geometric(E2, EINF),
    geometric(E3, EINF),
    geometric(E2, E3),
    geometric(E3, E1),
    geometric(E1, E2),
]


def pi_from_cga(x1, x2) -> np.ndarray:
    return grade4_coordinates(interpretation_plane(x1, x2))


def raw_pi_jacobian_cga(x1, x2) -> np.ndarray:
    """先对直线求交换子，再与 e0 作外积。"""
    L = cga_line(x1, x2)
    cols = []
    for Ej in TWIST_BASIS:
        dj = outer(E0, 0.5 * commutator(Ej, L))
        cols.append(grade4_coordinates(dj))
    return np.column_stack(cols)


