#include "p256.h"

namespace irodori {

namespace {

using u128 = unsigned __int128;

// A number below 2^256, its least significant 64 bits first.
struct U256 {
    uint64_t v[4];
};

bool is_zero(const U256 & a) {
    return (a.v[0] | a.v[1] | a.v[2] | a.v[3]) == 0;
}

bool equal(const U256 & a, const U256 & b) {
    return a.v[0] == b.v[0] && a.v[1] == b.v[1] && a.v[2] == b.v[2] && a.v[3] == b.v[3];
}

bool less(const U256 & a, const U256 & b) {
    for (int i = 3; i >= 0; i--) {
        if (a.v[i] != b.v[i]) return a.v[i] < b.v[i];
    }
    return false;
}

uint64_t add_into(U256 & r, const U256 & a, const U256 & b) {
    uint64_t carry = 0;
    for (int i = 0; i < 4; i++) {
        const u128 x = (u128) a.v[i] + b.v[i] + carry;
        r.v[i] = (uint64_t) x;
        carry = (uint64_t) (x >> 64);
    }
    return carry;
}

uint64_t sub_into(U256 & r, const U256 & a, const U256 & b) {
    uint64_t borrow = 0;
    for (int i = 0; i < 4; i++) {
        const u128 x = (u128) a.v[i] - b.v[i] - borrow;
        r.v[i] = (uint64_t) x;
        borrow = (uint64_t) (x >> 64) & 1;
    }
    return borrow;
}

U256 from_bytes(const uint8_t * p) {
    U256 a{};
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 8; j++) a.v[3 - i] = a.v[3 - i] << 8 | p[8 * i + j];
    }
    return a;
}

bool bit(const U256 & a, int i) {
    return (a.v[i / 64] >> (i % 64)) & 1;
}

// Arithmetic modulo an odd m below 2^256 on numbers below m, multiplying in Montgomery form (R = 2^256).
class Modulus {
public:
    explicit Modulus(const U256 & m) : m_(m) {
        uint64_t x = m.v[0];  // the inverse of m.v[0] to 3 bits; each step doubles them
        for (int i = 0; i < 5; i++) x *= 2 - m.v[0] * x;
        inv_ = 0 - x;
        U256 r{{1, 0, 0, 0}};
        for (int i = 0; i < 512; i++) r = add(r, r);
        r2_ = r;
        one_ = to(U256{{1, 0, 0, 0}});
    }

    const U256 & m() const { return m_; }
    const U256 & one() const { return one_; }

    U256 add(const U256 & a, const U256 & b) const {
        U256 r;
        if (add_into(r, a, b) || !less(r, m_)) sub_into(r, r, m_);
        return r;
    }

    U256 sub(const U256 & a, const U256 & b) const {
        U256 r;
        if (sub_into(r, a, b)) add_into(r, r, m_);
        return r;
    }

    U256 mul(const U256 & a, const U256 & b) const {
        uint64_t t[6] = {0, 0, 0, 0, 0, 0};
        for (int i = 0; i < 4; i++) {
            uint64_t c = 0;
            for (int j = 0; j < 4; j++) {
                const u128 x = (u128) a.v[j] * b.v[i] + t[j] + c;
                t[j] = (uint64_t) x;
                c = (uint64_t) (x >> 64);
            }
            u128 x = (u128) t[4] + c;
            t[4] = (uint64_t) x;
            t[5] = (uint64_t) (x >> 64);
            const uint64_t q = t[0] * inv_;
            x = (u128) q * m_.v[0] + t[0];
            c = (uint64_t) (x >> 64);
            for (int j = 1; j < 4; j++) {
                x = (u128) q * m_.v[j] + t[j] + c;
                t[j - 1] = (uint64_t) x;
                c = (uint64_t) (x >> 64);
            }
            x = (u128) t[4] + c;
            t[3] = (uint64_t) x;
            t[4] = t[5] + (uint64_t) (x >> 64);
        }
        U256 r{{t[0], t[1], t[2], t[3]}};
        if (t[4] || !less(r, m_)) sub_into(r, r, m_);
        return r;
    }

    U256 to(const U256 & a) const { return mul(a, r2_); }
    U256 from(const U256 & a) const { return mul(a, U256{{1, 0, 0, 0}}); }

    // a^(m-2), the inverse of a nonzero a when m is prime, both in Montgomery form.
    U256 inverse(const U256 & a) const {
        U256 e;
        sub_into(e, m_, U256{{2, 0, 0, 0}});
        U256 r = one_;
        for (int i = 255; i >= 0; i--) {
            r = mul(r, r);
            if (bit(e, i)) r = mul(r, a);
        }
        return r;
    }

private:
    U256 m_;
    uint64_t inv_;  // -1/m modulo 2^64
    U256 r2_;       // R^2 modulo m
    U256 one_;
};

const U256 kP{{0xFFFFFFFFFFFFFFFFULL, 0x00000000FFFFFFFFULL, 0x0000000000000000ULL, 0xFFFFFFFF00000001ULL}};
const U256 kN{{0xF3B9CAC2FC632551ULL, 0xBCE6FAADA7179E84ULL, 0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFF00000000ULL}};
const U256 kB{{0x3BCE3C3E27D2604BULL, 0x651D06B0CC53B0F6ULL, 0xB3EBBD55769886BCULL, 0x5AC635D8AA3A93E7ULL}};
const U256 kGx{{0xF4A13945D898C296ULL, 0x77037D812DEB33A0ULL, 0xF8BCE6E563A440F2ULL, 0x6B17D1F2E12C4247ULL}};
const U256 kGy{{0xCBB6406837BF51F5ULL, 0x2BCE33576B315ECEULL, 0x8EE7EB4A7C0F9E16ULL, 0x4FE342E2FE1A7F9BULL}};

const Modulus & field() {
    static const Modulus f(kP);
    return f;
}

const Modulus & order() {
    static const Modulus n(kN);
    return n;
}

// Jacobian coordinates in the field's Montgomery form: (X/Z^2, Y/Z^3); Z = 0 is the point at infinity.
struct Point {
    U256 x, y, z;
};

Point infinity() {
    return Point{field().one(), field().one(), U256{{0, 0, 0, 0}}};
}

// dbl-2001-b of the Explicit-Formulas Database, for a = -3.
Point twice(const Point & p) {
    const Modulus & f = field();
    if (is_zero(p.z) || is_zero(p.y)) return infinity();
    const U256 delta = f.mul(p.z, p.z);
    const U256 gamma = f.mul(p.y, p.y);
    const U256 beta = f.mul(p.x, gamma);
    U256 alpha = f.mul(f.sub(p.x, delta), f.add(p.x, delta));
    alpha = f.add(f.add(alpha, alpha), alpha);
    const U256 beta4 = f.add(f.add(beta, beta), f.add(beta, beta));
    const U256 beta8 = f.add(beta4, beta4);
    Point r;
    r.x = f.sub(f.mul(alpha, alpha), beta8);
    const U256 yz = f.add(p.y, p.z);
    r.z = f.sub(f.sub(f.mul(yz, yz), gamma), delta);
    U256 gamma8 = f.mul(gamma, gamma);
    gamma8 = f.add(gamma8, gamma8);
    gamma8 = f.add(gamma8, gamma8);
    gamma8 = f.add(gamma8, gamma8);
    r.y = f.sub(f.mul(alpha, f.sub(beta4, r.x)), gamma8);
    return r;
}

// Any two points, equal, opposite or at infinity included: a verifier that skips those cases rejects some valid
// signatures or accepts some forged ones.
Point sum(const Point & p, const Point & q) {
    const Modulus & f = field();
    if (is_zero(p.z)) return q;
    if (is_zero(q.z)) return p;
    const U256 z1z1 = f.mul(p.z, p.z);
    const U256 z2z2 = f.mul(q.z, q.z);
    const U256 u1 = f.mul(p.x, z2z2);
    const U256 u2 = f.mul(q.x, z1z1);
    const U256 s1 = f.mul(f.mul(p.y, q.z), z2z2);
    const U256 s2 = f.mul(f.mul(q.y, p.z), z1z1);
    if (equal(u1, u2)) return equal(s1, s2) ? twice(p) : infinity();
    const U256 h = f.sub(u2, u1);
    const U256 r = f.sub(s2, s1);
    const U256 hh = f.mul(h, h);
    const U256 hhh = f.mul(h, hh);
    const U256 v = f.mul(u1, hh);
    Point out;
    out.x = f.sub(f.sub(f.mul(r, r), hhh), f.add(v, v));
    out.y = f.sub(f.mul(r, f.sub(v, out.x)), f.mul(s1, hhh));
    out.z = f.mul(f.mul(p.z, q.z), h);
    return out;
}

}  // namespace

bool p256_verify(const uint8_t public_key[64], const uint8_t hash[32], const uint8_t r_bytes[32], const uint8_t s_bytes[32]) {
    const Modulus & f = field();
    const Modulus & n = order();
    const U256 r = from_bytes(r_bytes), s = from_bytes(s_bytes);
    if (is_zero(r) || !less(r, kN) || is_zero(s) || !less(s, kN)) return false;
    const U256 qx = from_bytes(public_key), qy = from_bytes(public_key + 32);
    if (!less(qx, kP) || !less(qy, kP)) return false;
    const Point q{f.to(qx), f.to(qy), f.one()};
    const U256 x3 = f.mul(f.mul(q.x, q.x), q.x);
    const U256 three_x = f.add(f.add(q.x, q.x), q.x);
    if (!equal(f.mul(q.y, q.y), f.add(f.sub(x3, three_x), f.to(kB)))) return false;

    // A 256-bit hash is below 2^256 < 2n, so one subtraction reduces it modulo n.
    U256 e = from_bytes(hash);
    if (!less(e, kN)) sub_into(e, e, kN);
    const U256 w = n.inverse(n.to(s));
    const U256 u1 = n.from(n.mul(n.to(e), w));
    const U256 u2 = n.from(n.mul(n.to(r), w));

    const Point g{f.to(kGx), f.to(kGy), f.one()};
    const Point gq = sum(g, q);
    Point acc = infinity();
    for (int i = 255; i >= 0; i--) {
        acc = twice(acc);
        const bool a = bit(u1, i), b = bit(u2, i);
        if (a && b) {
            acc = sum(acc, gq);
        } else if (a) {
            acc = sum(acc, g);
        } else if (b) {
            acc = sum(acc, q);
        }
    }
    if (is_zero(acc.z)) return false;
    const U256 zi = f.inverse(acc.z);
    U256 x = f.from(f.mul(acc.x, f.mul(zi, zi)));
    if (!less(x, kN)) sub_into(x, x, kN);  // x < p < 2n
    return equal(x, r);
}

}  // namespace irodori
