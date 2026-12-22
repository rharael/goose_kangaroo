// Kangaroo Goose v0.1 - coletor de pontos distintos (CPU), Etapa 2.
//
// Etapa 1: aritmetica U256 / mod p, ponto (afim + Jacobiano),
// tratamento do alvo, CLI, exibicao da configuracao e teste do
// exemplo p140.
// Etapa 2: mp opcional (padrao = RANGE), tabela Jumps1 (512),
// walk single-thread monotono (tamed/wild_pos somam, wild_neg
// subtrai), deteccao de DP, arquivos .bin com append e salvamento
// periodico. SEM Jumps2/Jumps3, SEM variacao de sinal, SEM loop,
// SEM colisao ou reconstrucao de k.
// Etapa 3: inversao binaria (DIV_62 / Euclides binario, Ec.cpp)
// + inversao em lote de Montgomery (1 inversao por rodada de 16
// cangurus, como o KernelA do RCKangaroo com PNT_GROUP_CNT 24).
// Single-thread: multi-thread fica para depois, quando o
// single-thread estiver medido — o ganho multiplica pelos threads.
// SEM GPU/asm: Goose nao tem _umul128 nem asm inline.
// Seed (2026-12-20): aleatoria a cada execucao por padrao
// (random_seed()), ou -seed <u64> para reproduzir. A seed
// determina a tabela de saltos E as posicoes iniciais dos
// cangurus (start seed = seed + 1). Mensagem de salvamento com
// data/hora local UTC-3 no formato [hh:mm dd/mm/aa].
// Uso:
//   goose run kangaroo.goose -target <compacto hex> -range 140 -mp 144
//   goose run kangaroo.goose -test        (teste de referencia p140)
//   goose run kangaroo.goose -help
//
// Toda a saida e ASCII puro (o console Windows embaralha UTF-8).
// Os comentarios do fonte continuam em portugues.
//
// Base: ESPEC.md (contrato) e ANALISE.md (repos RetiredC).
// Aritmetica mod p com reducao rapida como no MulModP do Ec.cpp
// do RCKangaroo: p = 2^256 - 2^32 - 977, logo 2^256 = 2^32 + 977
// (mod p), e o alto do produto de 512 bits e dobrado com esse
// fator. O produto em si usa limbs de 32 bits (como a calculadora
// em calc.goose): o produto de dois limbs u32 cabe num u64, e o
// carry fica visivel em vez de acidental.

import std;
import os;

// ---- tipos de tamanho fixo --------------------------------------------
// Tudo aqui e tamanho fixo: U256, U320, Pt e Jac podem ser copiados
// e devolvidos por valor. Nada de arrays cresciveis dentro da
// aritmetica (regra da especificacao §7.8 sobre ciclos recursivos).

struct U256 { d: u64[4] }   // little-endian: d[0] e o limb menos significativo
struct U320 { d: u64[5] }   // 5 limbs, para os dobramentos da reducao mod p
struct Pt { x: U256, y: U256, inf: bool }          // ponto afim
struct Jac { x: U256, y: U256, z: U256, inf: bool } // ponto Jacobiano

// ---- constantes secp256k1 ----------------------------------------------

fn field_p() -> U256 {
    // p = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F
    return U256 { [0xFFFFFFFEFFFFFC2F, 0xFFFFFFFFFFFFFFFF,
                   0xFFFFFFFFFFFFFFFF, 0xFFFFFFFFFFFFFFFF] };
}

fn order_n() -> U256 {
    // n = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
    return U256 { [0xBFD25E8CD0364141, 0xBAAEDCE6AF48A03B,
                   0xFFFFFFFFFFFFFFFE, 0xFFFFFFFFFFFFFFFF] };
}

fn kc_val() -> U256 {
    // KC = 3 * 2^158: bits 158 e 159, isto e, d[2] = 3 << 30
    return U256 { [0, 0, 0x00000000C0000000, 0] };
}

fn gen_x() -> U256 {
    // G.x = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798
    return U256 { [0x59F2815B16F81798, 0x029BFCDB2DCE28D9,
                   0x55A06295CE870B07, 0x79BE667EF9DCBBAC] };
}

fn gen_y() -> U256 {
    // G.y = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8
    return U256 { [0x9C47D08FFB10D4B8, 0xFD17B448A6855419,
                   0x5DA4FBFC0E1108A8, 0x483ADA7726A3C465] };
}

fn gen_pt() -> Pt { return Pt { gen_x(), gen_y(), false }; }

// 2^256 mod p = 2^32 + 977 = 0x1000003D1. E o fator da reducao rapida.
fn p_rev() -> u64 { return 0x1000003D1; }

// ---- U256: basico -------------------------------------------------------

fn u256_zero() -> U256 { return U256 { [0, 0, 0, 0] }; }
fn u256_one() -> U256 { return U256 { [1, 0, 0, 0] }; }

fn u256_from_u64(v: u64) -> U256 { return U256 { [v, 0, 0, 0] }; }

fn u256_pow2(e: i64) -> U256 {
    var r = u256_zero();
    r.d[e / 64] = 1 as u64 << (e % 64);
    return r;
}

fn u256_eq(a: U256, b: U256) -> bool {
    return a.d[0] == b.d[0] && a.d[1] == b.d[1] &&
           a.d[2] == b.d[2] && a.d[3] == b.d[3];
}

fn u256_is_zero(a: U256) -> bool {
    return a.d[0] == 0 && a.d[1] == 0 && a.d[2] == 0 && a.d[3] == 0;
}

// -1 se a < b, 0 se a == b, 1 se a > b.
fn u256_cmp(a: U256, b: U256) -> i64 {
    var i = 4;
    while i > 0 {
        i--;
        if a.d[i] != b.d[i] {
            return if a.d[i] > b.d[i] { 1 } else { -1 };
        }
    }
    return 0;
}

// Soma com carry de saida (0 ou 1): valor = r + carry * 2^256.
fn u256_add(a: U256, b: U256) -> U256, u64 {
    var r = u256_zero();
    var c: u64 = 0;
    for i in 4 {
        let s, k = add_carry(a.d[i], b.d[i], c);
        r.d[i] = s;
        c = k;
    }
    return r, c;
}

// Subtracao com borrow de saida (0 ou 1): valor = r - borrow * 2^256.
fn u256_sub(a: U256, b: U256) -> U256, u64 {
    var r = u256_zero();
    var c: u64 = 0;
    for i in 4 {
        let d, k = sub_borrow(a.d[i], b.d[i], c);
        r.d[i] = d;
        c = k;
    }
    return r, c;
}

// Deslocamento para a direita por n bits (0 <= n < 256).
fn u256_shr(a: U256, n: i64) -> U256 {
    var r = u256_zero();
    let limb = n / 64;
    let bit = n % 64;
    for i in 4 {
        let src = i + limb;
        if src < 4 {
            var v = a.d[src] >> bit;
            if bit > 0 && src + 1 < 4 {
                v = v | (a.d[src + 1] << (64 - bit));
            }
            r.d[i] = v;
        }
    }
    return r;
}

fn u256_bit(a: U256, i: i64) -> bool {
    return (a.d[i / 64] >> (i % 64)) & 1 != 0;
}

fn u256_bitlen(a: U256) -> i64 {
    var i = 4;
    while i > 0 {
        i--;
        if a.d[i] != 0 {
            var bits = 0;
            var top = a.d[i];
            while top > 0 { bits++; top = top >> 1; }
            return i * 64 + bits;
        }
    }
    return 0;
}

// r = r * 16 + digit, no lugar (devolve o novo valor). Usado para
// montar um U256 digito hexadecimal a digito.
fn u256_mul16_add(a: U256, digit: u64) -> U256 {
    var r = a;
    var carry: u64 = 0;
    for i in 4 {
        let nc = r.d[i] >> 60;
        r.d[i] = (r.d[i] << 4) | carry;
        carry = nc;
    }
    let s, k = add_carry(r.d[0], digit, 0);
    r.d[0] = s;
    var c = k;
    var i = 1;
    while c != 0 && i < 4 {
        let s2, k2 = add_carry(r.d[i], 0, c);
        r.d[i] = s2;
        c = k2;
        i++;
    }
    return r;
}

// Le uma string hexadecimal (sem 0x) para U256. false se houver um
// caractere que nao e hex, ou se o valor nao cabe em 256 bits
// (nesse caso os bits altos sao descartados pelo deslocamento;
// o chamador so usa strings de ate 64 digitos).
fn u256_from_hex(s: const u8[:]) -> U256, bool {
    var r = u256_zero();
    for i in s.len {
        let hv = ascii::hex_value(s[i]);
        if hv < 0 { return r, false; }
        r = u256_mul16_add(r, hv as u64);
    }
    return r, true;
}

// Escreve o valor em hexadecimal, 64 digitos minusculos com zeros
// a esquerda, no buffer de saida.
fn u256_hex(out: u8[>..]&, a: U256) {
    var i = 4;
    while i > 0 {
        i--;
        format_uint(out, a.d[i], 16, 16, '0');
    }
}

// ---- aritmetica de campo mod p ------------------------------------------
// Invariante: todo valor de campo esta em [0, p).

fn fp_add(a: U256, b: U256) -> U256 {
    let p = field_p();
    let s, carry = u256_add(a, b);
    if carry != 0 {
        // s = a + b - 2^256; soma 2^256 mod p = 2^32 + 977.
        // s < 2^256 - 2*(2^32+977), entao s + C nao tem carry.
        let t, c2 = u256_add(s, u256_from_u64(p_rev()));
        var r = t;
        if c2 != 0 {
            // Nao deve acontecer; se acontecer, dobra mais uma vez.
            let t2, c3 = u256_add(t, u256_from_u64(p_rev()));
            r = t2;
            if c3 != 0 { return r; }
        }
        if u256_cmp(r, p) >= 0 {
            let d, brw = u256_sub(r, p);
            return d;
        }
        return r;
    }
    if u256_cmp(s, p) >= 0 {
        let d, brw = u256_sub(s, p);
        return d;
    }
    return s;
}

fn fp_sub(a: U256, b: U256) -> U256 {
    let d, borrow = u256_sub(a, b);
    if borrow != 0 {
        let s, c = u256_add(d, field_p());
        return s;
    }
    return d;
}

fn fp_neg(a: U256) -> U256 {
    if u256_is_zero(a) { return a; }
    let d, brw = u256_sub(field_p(), a);
    return d;
}

// a * m em 320 bits: devolve os 256 bits baixos e o limb alto
// (valor = low + carry * 2^256). m tem que ser pequeno (<= 2^33),
// para o carry caber sem overflow: carry = hi + k, hi < m.
fn fp_mul_small(a: U256, m: u64) -> U256, u64 {
    var r = u256_zero();
    var carry: u64 = 0;
    for i in 4 {
        let hi, lo = mul_wide(a.d[i], m);
        let s, k = add_carry(lo, carry, 0);
        r.d[i] = s;
        carry = hi + k;
    }
    return r, carry;
}

// a * m mod p, para m pequeno (2, 3, 4, 8 nas formulas de ponto).
// O carry do produto e no maximo 7, entao o dobramento cabe.
fn fp_mul_small_mod(a: U256, m: u64) -> U256 {
    let lo, carry = fp_mul_small(a, m);
    let v = U320 { [lo.d[0], lo.d[1], lo.d[2], lo.d[3], carry] };
    return fold5(v);
}

// Soma de 5 limbs com carry de saida.
fn u320_add(a: U320, b: U320) -> U320, u64 {
    var r = U320 { [0, 0, 0, 0, 0] };
    var c: u64 = 0;
    for i in 5 {
        let s, k = add_carry(a.d[i], b.d[i], c);
        r.d[i] = s;
        c = k;
    }
    return r, c;
}

// Reduz um valor de 5 limbs (top < 2^33) para mod p.
// Cada rodada dobra o limb alto com 2^256 = 2^32 + 977 (mod p):
// o topo encolhe (2^33 -> <=2 -> <=1 -> 0) e em no maximo 5
// rodadas some. No fim, uma subtracao condicional de p basta,
// porque o valor final e < 2^256 < 2p.
fn fold5(v: U320) -> U256 {
    var cur = v;
    let cval = p_rev();
    var k = 0;
    while k < 5 {
        if cur.d[4] == 0 { break; }
        // top * C tem no maximo 66 bits: mul_wide devolve
        // top*C = lo + hi * 2^64 (hi deslocado de 64 bits, nao de
        // 256!). Somar lo no limb 0 e hi no limb 1, propagando o
        // carry; o carry que sai do limb 3 vira o novo topo (0 ou 1).
        let hi, lo = mul_wide(cur.d[4], cval);
        var carry: u64 = 0;
        let s0, k0 = add_carry(cur.d[0], lo, 0);
        cur.d[0] = s0;
        carry = k0;
        let s1, k1 = add_carry(cur.d[1], hi, carry);
        cur.d[1] = s1;
        carry = k1;
        for i in 2..4 {
            let si, ki = add_carry(cur.d[i], 0, carry);
            cur.d[i] = si;
            carry = ki;
        }
        cur.d[4] = carry;
        k++;
    }
    let low = U256 { [cur.d[0], cur.d[1], cur.d[2], cur.d[3]] };
    if u256_cmp(low, field_p()) >= 0 {
        let d, brw = u256_sub(low, field_p());
        return d;
    }
    return low;
}

// Multiplicacao mod p com reducao rapida, como no MulModP do Ec.cpp:
// produto de 512 bits (limbs u32, sem overflow), depois o alto
// (256 bits) e dobrado com 2^32 + 977 e somado ao baixo.
// Versao de referencia em u32, usada nos testes para comparar
// com o fp_mul em u64.
fn fp_mul_u32(a: U256, b: U256) -> U256 {
    var a32: u32[8] = [0, 0, 0, 0, 0, 0, 0, 0];
    var b32: u32[8] = [0, 0, 0, 0, 0, 0, 0, 0];
    for i in 4 {
        a32[2 * i] = a.d[i] as! u32;
        a32[2 * i + 1] = (a.d[i] >> 32) as! u32;
        b32[2 * i] = b.d[i] as! u32;
        b32[2 * i + 1] = (b.d[i] >> 32) as! u32;
    }
    var p32: u32[16] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    for i in 8 {
        var carry: u64 = 0;
        for j in 8 {
            let x: u64 = a32[i];
            let y: u64 = b32[j];
            let lo32: u64 = p32[i + j];
            let t = lo32 + x * y + carry;
            p32[i + j] = t as! u32;
            carry = t >> 32;
        }
        p32[i + 8] = carry as! u32;
    }
    var pr: u64[8] = [0, 0, 0, 0, 0, 0, 0, 0];
    for i in 8 {
        let lo32: u64 = p32[2 * i];
        let hi32: u64 = p32[2 * i + 1];
        pr[i] = lo32 | (hi32 << 32);
    }
    let lo = U256 { [pr[0], pr[1], pr[2], pr[3]] };
    let hi = U256 { [pr[4], pr[5], pr[6], pr[7]] };
    // alto * (2^32 + 977), em 5 limbs.
    let fhi, fcarry = fp_mul_small(hi, p_rev());
    let fold1 = U320 { [fhi.d[0], fhi.d[1], fhi.d[2], fhi.d[3], fcarry] };
    let lo5 = U320 { [lo.d[0], lo.d[1], lo.d[2], lo.d[3], 0] };
    let s, sc = u320_add(lo5, fold1);
    return fold5(s);
}

fn fp_sq(a: U256) -> U256 { return fp_mul(a, a); }

// Multiplicacao mod p em limbs u64, estilo JLP (ModMulK1):
// 16 mul_wide (64x64->128, o equivalente ao _umul128) em vez
// das 64 multiplicacoes 32x32 do fp_mul_u32. O produto de
// 512 bits vai para pr[8]; o fold (alto * (2^32+977) + baixo)
// reusa fp_mul_small + u320_add + fold5.
fn fp_mul(a: U256, b: U256) -> U256 {
    var pr: u64[8] = [0, 0, 0, 0, 0, 0, 0, 0];
    for i in 4 {
        // t = a.d[i] * b, em 5 limbs.
        var t: u64[5] = [0, 0, 0, 0, 0];
        var c: u64 = 0;
        for j in 4 {
            let hi, lo = mul_wide(a.d[i], b.d[j]);
            let s, k = add_carry(lo, c, 0);
            t[j] = s;
            // hi <= 2^64-2 (o maximo e a=b=2^64-1, hi=2^64-2),
            // entao hi + k nao estoura u64.
            c = hi + k;
        }
        t[4] = c;
        // Soma t, deslocado de i limbs, em pr.
        var carry: u64 = 0;
        for j in 5 {
            let s, k = add_carry(pr[i + j], t[j], carry);
            pr[i + j] = s;
            carry = k;
        }
        var idx = i + 5;
        while carry != 0 && idx < 8 {
            let s, k = add_carry(pr[idx], 0, carry);
            pr[idx] = s;
            carry = k;
            idx++;
        }
    }
    let lo = U256 { [pr[0], pr[1], pr[2], pr[3]] };
    let hi = U256 { [pr[4], pr[5], pr[6], pr[7]] };
    let fhi, fcarry = fp_mul_small(hi, p_rev());
    let fold1 = U320 { [fhi.d[0], fhi.d[1], fhi.d[2], fhi.d[3], fcarry] };
    let lo5 = U320 { [lo.d[0], lo.d[1], lo.d[2], lo.d[3], 0] };
    let s, sc = u320_add(lo5, fold1);
    return fold5(s);
}

// a^e mod p, por quadrados, bit a bit (256 bits, sem recursao).
// Usado para inverso (e = p-2) e raiz quadrada (e = (p+1)/4).
fn fp_pow(a: U256, e: U256) -> U256 {
    var result = u256_one();
    var base = a;
    for i in 256 {
        if u256_bit(e, i) {
            result = fp_mul(result, base);
        }
        base = fp_mul(base, base);
    }
    return result;
}

// Inverso mod p por Fermat: a^(p-2). So para setup e para
// comparar com a inversao binaria nos testes.
fn fp_inv_fermat(a: U256) -> U256 {
    let e, brw = u256_sub(field_p(), u256_from_u64(2));
    return fp_pow(a, e);
}

// Metade de x mod p, como inteiro em [0, p): se x e par, x/2;
// se e impar, (x + p)/2 (p e impar, x+p e par). x+p pode passar
// de 2^256: o carry vira o bit 255 do resultado.
fn fp_halve_modp(x: U256) -> U256 {
    if (x.d[0] & 1) == 0 { return u256_shr(x, 1); }
    let s, carry = u256_add(x, field_p());
    var r = u256_shr(s, 1);
    if carry != 0 { r.d[3] = r.d[3] | (1 as u64 << 63); }
    return r;
}

// Inverso mod p por Euclides binario (o DIV_62 do Ec.cpp, na
// forma de Euclides estendido binario): so shifts, somas e
// subtracoes de U256, nenhuma multiplicacao mod p. Invariante:
// u = a*x1 (mod p), v = a*x2 (mod p); quando u ou v chega a 1,
// o x correspondente e o inverso. Testado em Python contra
// Fermat em 200 valores aleatorios antes de portar.
fn fp_inv_bin(a: U256) -> U256 {
    if u256_is_zero(a) { return u256_zero(); }
    var u = a;
    var v = field_p();
    var x1 = u256_one();
    var x2 = u256_zero();
    let one = u256_one();
    var iters = 0;
    while !u256_eq(u, one) && !u256_eq(v, one) && iters < 1000 {
        iters++;
        while (u.d[0] & 1) == 0 && !u256_is_zero(u) {
            u = u256_shr(u, 1);
            x1 = fp_halve_modp(x1);
        }
        while (v.d[0] & 1) == 0 && !u256_is_zero(v) {
            v = u256_shr(v, 1);
            x2 = fp_halve_modp(x2);
        }
        if u256_cmp(u, v) >= 0 {
            let d, brw = u256_sub(u, v);
            u = d;
            x1 = fp_sub(x1, x2);
        } else {
            let d, brw = u256_sub(v, u);
            v = d;
            x2 = fp_sub(x2, x1);
        }
    }
    if u256_eq(u, one) { return x1; }
    return x2;
}

// ---- DRS62 (JLP, metodo de Pornin) ----------------------------------------
// Inteiro com sinal, magnitude em 6 limbs (384 bits, folga para os
// produtos intermediarios, que chegam a ~2^319).
struct S384 { neg: bool, m: u64[6] }

fn s384_zero() -> S384 { return S384 { false, [0, 0, 0, 0, 0, 0] }; }

fn s384_from_u256(a: U256) -> S384 {
    return S384 { false, [a.d[0], a.d[1], a.d[2], a.d[3], 0, 0] };
}

fn s384_is_zero(a: S384) -> bool {
    for i in 6 { if a.m[i] != 0 { return false; } }
    return true;
}

fn s384_neg(a: S384) -> S384 {
    if s384_is_zero(a) { return a; }
    return S384 { !a.neg, a.m };
}

// magnitude * |c|, c i64 (pode ser negativo; o sinal vai para neg).
fn s384_mul_i64(a: S384, c: i64) -> S384 {
    if c == 0 || s384_is_zero(a) { return s384_zero(); }
    let neg = a.neg != (c < 0);
    let m: u64 = if c < 0 { 0 - (c as u64) } else { c as u64 };
    var r: u64[6] = [0, 0, 0, 0, 0, 0];
    var carry: u64 = 0;
    for i in 6 {
        let hi, lo = mul_wide(a.m[i], m);
        let s, k = add_carry(lo, carry, 0);
        r[i] = s;
        carry = hi + k;
    }
    return S384 { neg, r };
}

fn mag_cmp(a: u64[6], b: u64[6]) -> i64 {
    var i = 6;
    while i > 0 {
        i--;
        if a[i] != b[i] { return if a[i] > b[i] { 1 } else { -1 }; }
    }
    return 0;
}

fn mag_add(a: u64[6], b: u64[6]) -> u64[6], u64 {
    var r: u64[6] = [0, 0, 0, 0, 0, 0];
    var c: u64 = 0;
    for i in 6 {
        let s, k = add_carry(a[i], b[i], c);
        r[i] = s;
        c = k;
    }
    return r, c;
}

fn mag_sub(a: u64[6], b: u64[6]) -> u64[6] {
    // a - b, assume a >= b.
    var r: u64[6] = [0, 0, 0, 0, 0, 0];
    var brw: u64 = 0;
    for i in 6 {
        let d, k = sub_borrow(a[i], b[i], brw);
        r[i] = d;
        brw = k;
    }
    return r;
}

fn s384_add(a: S384, b: S384) -> S384 {
    if a.neg == b.neg {
        let r, _c = mag_add(a.m, b.m);
        if s384_is_zero(S384 { false, r }) { return s384_zero(); }
        return S384 { a.neg, r };
    }
    let cmp = mag_cmp(a.m, b.m);
    if cmp == 0 { return s384_zero(); }
    if cmp > 0 {
        return S384 { a.neg, mag_sub(a.m, b.m) };
    }
    return S384 { b.neg, mag_sub(b.m, a.m) };
}

fn s384_shr62(a: S384) -> S384 {
    // Desloca a magnitude 62 bits para a direita (divisao exata
    // por 2^62, garantida pelo algoritmo); o sinal se mantem.
    var r: u64[6] = [0, 0, 0, 0, 0, 0];
    for i in 6 {
        var v = a.m[i] >> 62;
        if i < 5 { v = v | (a.m[i + 1] << 2); }
        r[i] = v;
    }
    if s384_is_zero(S384 { false, r }) { return s384_zero(); }
    return S384 { a.neg, r };
}

// Inverso de P_low mod 2^64, negado (MM64 do JLP), por Newton.
fn mm64_val() -> u64 {
    let pl = field_p().d[0];
    var x: u64 = 1;
    for i in 6 {
        x = x * (2 - pl * x);
    }
    return 0 - x;
}

// DivStep62 de Pornin (o ramo #if 1 do JLP): devolve a matriz
// 2x2 (uu, uv, vu, vv) como i64. u e v sao positivos.
fn divstep62(u: U256, v: U256, pos: i64&) -> i64, i64, i64, i64 {
    var p = pos;
    while p >= 1 && (u.d[p] | v.d[p]) == 0 { p--; }
    var uh: u64;
    var vh: u64;
    if p == 0 {
        uh = u.d[0];
        vh = v.d[0];
    } else {
        let s = clz(u.d[p] | v.d[p]);
        if s == 0 {
            uh = u.d[p];
            vh = v.d[p];
        } else {
            uh = (u.d[p] << s) | (u.d[p - 1] >> (64 - s));
            vh = (v.d[p] << s) | (v.d[p - 1] >> (64 - s));
        }
    }
    pos = p;
    var u0 = u.d[0];
    var v0 = v.d[0];
    var bit_count: i64 = 62;
    var uu: i64 = 1;
    var uv: i64 = 0;
    var vu: i64 = 0;
    var vv: i64 = 1;
    while true {
        let zeros = ctz(v0 | ((1 as u64) << (bit_count as u64)));
        vh = vh >> (zeros as u64);
        v0 = v0 >> (zeros as u64);
        uu = uu << (zeros as u64);
        uv = uv << (zeros as u64);
        bit_count = bit_count - zeros;
        if bit_count <= 0 { break; }
        if vh < uh {
            let t = uh; uh = vh; vh = t;
            let t2 = u0; u0 = v0; v0 = t2;
            let t3 = uu; uu = vu; vu = t3;
            let t4 = uv; uv = vv; vv = t4;
        }
        vh = vh - uh;
        v0 = v0 - u0;
        vu = vu - uu;
        vv = vv - uv;
    }
    return uu, uv, vu, vv;
}

fn fp_inv_drs62(a: U256) -> U256 {
    if u256_is_zero(a) { return u256_zero(); }
    let mm64 = mm64_val();
    var u = field_p();
    var v = a;
    var r = s384_zero();
    var s = s384_from_u256(u256_one());
    var pos: i64 = 3;
    var iters = 0;
    while !u256_is_zero(v) && iters < 100 {
        iters++;
        let uu, uv, vu, vv = divstep62(u, v, pos);
        // u' = uu*u + uv*v, v' = vu*u + vv*v (podem ser negativos)
        let un = s384_add(s384_mul_i64(s384_from_u256(u), uu),
                          s384_mul_i64(s384_from_u256(v), uv));
        let vn = s384_add(s384_mul_i64(s384_from_u256(u), vu),
                          s384_mul_i64(s384_from_u256(v), vv));
        // Torna u,v positivos, virando o sinal da linha da matriz.
        var uu2 = uu;
        var uv2 = uv;
        var vu2 = vu;
        var vv2 = vv;
        var un2 = un;
        var vn2 = vn;
        if un.neg {
            un2 = s384_neg(un);
            uu2 = -uu;
            uv2 = -uv;
        }
        if vn.neg {
            vn2 = s384_neg(vn);
            vu2 = -vu;
            vv2 = -vv;
        }
        // u,v tambem sao deslocados 62 bits (como r,s) — era o
        // bug: antes eles nao eram deslocados.
        let un3 = s384_shr62(un2);
        let vn3 = s384_shr62(vn2);
        u = U256 { [un3.m[0], un3.m[1], un3.m[2], un3.m[3]] };
        v = U256 { [vn3.m[0], vn3.m[1], vn3.m[2], vn3.m[3]] };
        // r' = uu*r + uv*s, s' = vu*r + vv*s (com os sinais virados)
        var rn = s384_add(s384_mul_i64(r, uu2),
                          s384_mul_i64(s, uv2));
        var sn = s384_add(s384_mul_i64(r, vu2),
                          s384_mul_i64(s, vv2));
        // Soma multiplo de P para tornar divisivel por 2^62.
        // rn/sn estao em sinal-magnitude: o limb baixo com sinal
        // e (0 - mag) quando negativo (o JLP usa complemento de 2,
        // onde o limb baixo ja e esse valor).
        let rn_low: u64 = if rn.neg { 0 - rn.m[0] } else { rn.m[0] };
        let sn_low: u64 = if sn.neg { 0 - sn.m[0] } else { sn.m[0] };
        let r0 = (rn_low * mm64) & 0x3FFFFFFFFFFFFFFF;
        let s0 = (sn_low * mm64) & 0x3FFFFFFFFFFFFFFF;
        let r0p = s384_mul_i64(s384_from_u256(field_p()), r0 as i64);
        let s0p = s384_mul_i64(s384_from_u256(field_p()), s0 as i64);
        rn = s384_add(rn, r0p);
        sn = s384_add(sn, s0p);
        r = s384_shr62(rn);
        s = s384_shr62(sn);
    }
    if !u256_eq(u, u256_one()) { return u256_zero(); }
    // Normaliza r para [0, p).
    var rr = r;
    let pp = s384_from_u256(field_p());
    while rr.neg {
        rr = s384_add(rr, pp);
    }
    while mag_cmp(rr.m, pp.m) >= 0 {
        rr = s384_add(rr, s384_neg(pp));
    }
    return U256 { [rr.m[0], rr.m[1], rr.m[2], rr.m[3]] };
}

// Inverso mod p: DRS62 (3,3x mais rapido que a binaria no
// benchmark compilado, ver invbench.goose). A binaria fica
// como referencia nos testes.
fn fp_inv(a: U256) -> U256 {
    return fp_inv_drs62(a);
}

// Raiz quadrada mod p: p = 3 mod 4, entao sqrt(a) = a^((p+1)/4).
// Devolve (raiz, true) se a for residuo quadratico, senao (lixo, false).
fn fp_sqrt(a: U256) -> U256, bool {
    let pp1, c = u256_add(field_p(), u256_one());
    let e = u256_shr(pp1, 2);
    let y = fp_pow(a, e);
    if u256_eq(fp_mul(y, y), a) { return y, true; }
    return y, false;
}

// ---- pontos: afim e Jacobiano -------------------------------------------
// Jacobiano (X, Y, Z) = afim (X/Z^2, Y/Z^3). A duplicacao e a adicao
// Jacobianas nao usam inversao; so a volta para afim usa 1 inversao.
// Formulas para a = 0 (secp256k1), as padrao de
// https://en.wikipedia.org/wiki/Jacobian_coordinates

fn pt_inf() -> Pt { return Pt { u256_zero(), u256_zero(), true }; }
fn jac_inf() -> Jac {
    return Jac { u256_zero(), u256_zero(), u256_zero(), true };
}

fn jac_from_pt(p: Pt) -> Jac {
    return Jac { p.x, p.y, u256_one(), p.inf };
}

fn jac_neg(a: Jac) -> Jac {
    return Jac { a.x, fp_neg(a.y), a.z, a.inf };
}

// Duplicacao Jacobiana. Se Y == 0, o dobro e o infinito.
fn jac_double(a: Jac) -> Jac {
    if a.inf { return a; }
    if u256_is_zero(a.y) { return jac_inf(); }
    let xx = fp_sq(a.x);
    let yy = fp_sq(a.y);
    let yyyy = fp_sq(yy);
    // S = 2 * ((X + YY)^2 - XX - YYYY) = 4 * X * YY
    let xpyy = fp_add(a.x, yy);
    let xpyy2 = fp_sq(xpyy);
    let s1 = fp_sub(fp_sub(xpyy2, xx), yyyy);
    let s = fp_mul_small_mod(s1, 2);
    // M = 3 * XX
    let m = fp_mul_small_mod(xx, 3);
    // T = M^2 - 2 * S
    let t = fp_sub(fp_sub(fp_sq(m), s), s);
    let x3 = t;
    let y3 = fp_sub(fp_mul(m, fp_sub(s, t)), fp_mul_small_mod(yyyy, 8));
    let z3 = fp_mul_small_mod(fp_mul(a.y, a.z), 2);
    return Jac { x3, y3, z3, false };
}

// Adicao Jacobiana generica (os dois pontos podem ter Z != 1).
fn jac_add(a: Jac, b: Jac) -> Jac {
    if a.inf { return b; }
    if b.inf { return a; }
    let z1z1 = fp_sq(a.z);
    let z2z2 = fp_sq(b.z);
    let u1 = fp_mul(a.x, z2z2);
    let u2 = fp_mul(b.x, z1z1);
    let s1 = fp_mul(fp_mul(a.y, b.z), z2z2);
    let s2 = fp_mul(fp_mul(b.y, a.z), z1z1);
    let h = fp_sub(u2, u1);
    if u256_is_zero(h) {
        if u256_eq(s1, s2) { return jac_double(a); }
        return jac_inf();
    }
    let r = fp_mul_small_mod(fp_sub(s2, s1), 2);
    let h2 = fp_mul_small_mod(h, 2);
    let i = fp_sq(h2);              // I = (2H)^2
    let j = fp_mul(h, i);           // J = H * I
    let v = fp_mul(u1, i);          // V = U1 * I
    let x3 = fp_sub(fp_sub(fp_sq(r), j), fp_mul_small_mod(v, 2));
    let y3 = fp_sub(fp_mul(r, fp_sub(v, x3)),
                    fp_mul_small_mod(fp_mul(s1, j), 2));
    let zsum = fp_add(a.z, b.z);
    let z3 = fp_mul(fp_sub(fp_sub(fp_sq(zsum), z1z1), z2z2), h);
    return Jac { x3, y3, z3, false };
}

// Jacobiano -> afim: 1 inversao (Fermat).
fn jac_to_affine(a: Jac) -> Pt {
    if a.inf { return pt_inf(); }
    let zinv = fp_inv(a.z);
    let zinv2 = fp_sq(zinv);
    let zinv3 = fp_mul(zinv2, zinv);
    return Pt { fp_mul(a.x, zinv2), fp_mul(a.y, zinv3), false };
}

fn pt_add(a: Pt, b: Pt) -> Pt {
    if a.inf { return b; }
    if b.inf { return a; }
    return jac_to_affine(jac_add(jac_from_pt(a), jac_from_pt(b)));
}

fn pt_neg(a: Pt) -> Pt {
    if a.inf { return a; }
    return Pt { a.x, fp_neg(a.y), false };
}

// Ponto duplicado n vezes (n duplicacoes Jacobianas seguidas).
fn pt_double_n(p: Pt, n: i64) -> Pt {
    var j = jac_from_pt(p);
    for i in n { j = jac_double(j); }
    return jac_to_affine(j);
}

// Multiplicacao escalar Jacobiana, double-and-add do bit mais
// significativo ao menos significativo. k = 0 devolve o infinito.
fn scalar_mul_pt(k: U256, base: Pt) -> Pt {
    var r = jac_inf();
    let basej = jac_from_pt(base);
    let bits = u256_bitlen(k);
    var i = bits;
    while i > 0 {
        i--;
        r = jac_double(r);
        if u256_bit(k, i) { r = jac_add(r, basej); }
    }
    return jac_to_affine(r);
}

// ---- compressao / descompressao ------------------------------------------

fn pt_compact(out: u8[>..]&, p: Pt) {
    if p.inf { format(out, "inf"); return; }
    // Prefixo compacto sao dois caracteres: "02" ou "03".
    out.push('0');
    out.push(if (p.y.d[0] & 1) == 1 { '3' } else { '2' });
    u256_hex(out, p.x);
}

// y a partir de x, com a paridade pedida. y^2 = x^3 + 7.
// Devolve (y, false) se x nao esta na curva.
fn calc_y(x: U256, y_odd: bool) -> U256, bool {
    let x2 = fp_sq(x);
    let rhs = fp_add(fp_mul(x2, x), u256_from_u64(7));
    let y, ok = fp_sqrt(rhs);
    if !ok { return y, false; }
    let odd = (y.d[0] & 1) == 1;
    if odd != y_odd { return fp_neg(y), true; }
    return y, true;
}

fn parse_hex_byte(s: const u8[:]) -> u8, bool {
    let hi = ascii::hex_value(s[0]);
    let lo = ascii::hex_value(s[1]);
    if hi < 0 || lo < 0 { return 0, false; }
    return (hi * 16 + lo) as! u8, true;
}

// Le um ponto compacto (66 caracteres: 02/03 + X) ou nao compacto
// (130 caracteres: 04 + X + Y). Devolve (ponto, false) se o formato
// for invalido ou o ponto nao estiver na curva.
fn decompress(target: const u8[:]) -> Pt, bool {
    if target.len == 66 {
        let prefix, ok = parse_hex_byte(target[0..2]);
        if !ok || (prefix != 2 && prefix != 3) {
            return pt_inf(), false;
        }
        let x, okx = u256_from_hex(target[2..66]);
        if !okx { return pt_inf(), false; }
        let y, oky = calc_y(x, prefix == 3);
        if !oky { return pt_inf(), false; }
        return Pt { x, y, false }, true;
    }
    if target.len == 130 {
        let prefix, ok = parse_hex_byte(target[0..2]);
        if !ok || prefix != 4 { return pt_inf(), false; }
        let x, okx = u256_from_hex(target[2..66]);
        let y, oky = u256_from_hex(target[66..130]);
        if !okx || !oky { return pt_inf(), false; }
        let lhs = fp_sq(y);
        let rhs = fp_add(fp_mul(fp_sq(x), x), u256_from_u64(7));
        if !u256_eq(lhs, rhs) { return pt_inf(), false; }
        return Pt { x, y, false }, true;
    }
    return pt_inf(), false;
}

// ---- tratamento do alvo (ESPEC secao 3) -----------------------------------
// P1 = target * 2^(160-RANGE)  (duplicacoes)
// P2 = P1 - KC*G, KC = 3 * 2^158
// tratado = P2 / 2 se half on (vezes o inverso de 2 mod n),
//           P2 se half off.
// Devolve (P2, tratado).
fn treat_target(target: Pt, range: i64, half: i64) -> Pt, Pt {
    let p1 = pt_double_n(target, 160 - range);
    let kc_pt = scalar_mul_pt(kc_val(), gen_pt());
    let p2 = pt_add(p1, pt_neg(kc_pt));
    if half == 1 {
        // inverso de 2 mod n = (n + 1) / 2 (n e impar).
        let np1, c = u256_add(order_n(), u256_one());
        let inv2 = u256_shr(np1, 1);
        let treated = scalar_mul_pt(inv2, p2);
        return p2, treated;
    }
    return p2, p2;
}

// ---- Etapa 2: walk, DP e arquivos ---------------------------------------
// Kanguru: ponto atual, distancia' (escalar' do tame, ou offset'
// do wild, em unidades de G'), e tipo: 0 tame, 1 wild_pos, 2 wild_neg.
struct Kang { pt: Pt, dist: U256, kind: i64 }

// Deslocamento para a esquerda por n bits (0 <= n < 256).
fn u256_shl(a: U256, n: i64) -> U256 {
    var r = u256_zero();
    let limb = n / 64;
    let bit = n % 64;
    for i in 4 {
        if i >= limb {
            let src = i - limb;
            var v = a.d[src] << bit;
            if bit > 0 && src > 0 {
                v = v | (a.d[src - 1] >> (64 - bit));
            }
            r.d[i] = v;
        }
    }
    return r;
}

// U256 aleatorio uniforme em [0, 2^bits). bits pode ser 0..256.
fn rand_u256_bits(r: rng&, bits: i64) -> U256 {
    var v = u256_zero();
    for i in 4 {
        if i * 64 < bits {
            v.d[i] = rand_u64(r);
        }
    }
    if bits > 0 && bits < 256 && bits % 64 != 0 {
        let top = bits / 64;
        let mask = (1 as u64 << (bits % 64)) - 1;
        v.d[top] = v.d[top] & mask;
    }
    return v;
}

// DP: os dp bits MAIS significativos de X sao zero, isto e,
// X < 2^(256-dp). dp valido e 1..32, entao so o limb mais alto
// (d[3], bits 192..255) importa: os dp bits de cima dele tem
// que ser zero. Exemplo real 25dp do Wendel:
// 030000003f275d307efb61189dca54201b9410eb08d47d1edd3ab48beaa7195ff4
// X comeca com 0000003f..., 26 bits altos zerados. O ponto que
// saiu no teste anterior (dp=8, bits BAIXOS zerados, X terminando
// em ...00) nao era um DP nessa definicao. Corrigido 2026-12-20.
fn is_dp(x: U256, dp: i64) -> bool {
    // dp bits altos de d[3] zerados: d[3] < 2^(64-dp).
    return (x.d[3] >> (64 - dp)) == 0;
}

// Data/hora local no formato [hh:mm dd/mm/aa], para a mensagem
// de salvamento. Goose nao tem biblioteca de data: converte o
// relogio de parede (time_ns, segundos desde a epoca, UTC) com
// o algoritmo civil-from-days de Howard Hinnant, com offset
// fixo de -3h (horario de Brasilia/Fortaleza, sem horario de
// verao no Brasil desde 2019). So vale para esse fuso.
fn timestamp_now(out: u8[>..]&) {
    let local_s = time_ns() / 1000000000 - 3 * 3600;
    let days = local_s / 86400;
    let secs = local_s - days * 86400;
    let hh = secs / 3600;
    let mm = (secs - hh * 3600) / 60;
    let z = days + 719468;
    let era = z / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    var y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let dd = doy - (153 * mp + 2) / 5 + 1;
    let mo = mp + (if mp < 10 { 3 } else { -9 });
    if mo <= 2 { y++; }
    out.push('[');
    format_uint(out, hh as! u64, 10, 2, '0');
    out.push(':');
    format_uint(out, mm as! u64, 10, 2, '0');
    out.push(' ');
    format_uint(out, dd as! u64, 10, 2, '0');
    out.push('/');
    format_uint(out, mo as! u64, 10, 2, '0');
    out.push('/');
    format_uint(out, (y % 100) as! u64, 10, 2, '0');
    out.push(']');
}

// Escreve `count` bytes de v em big-endian, comecando no byte
// `start` (0 = byte mais significativo, 31 = menos significativo).
fn push_u256_be_range(out: u8[>..]&, v: U256, start: i64, count: i64) {
    for k in count {
        let byte_idx = start + k;
        let limb = (31 - byte_idx) / 8;
        let shift = (31 - byte_idx) % 8 * 8;
        out.push(((v.d[limb] >> shift) & 0xff) as! u8);
    }
}

// Registro wild, 53 bytes: compacto (33) + offset absoluto (20).
fn push_wild_rec(out: u8[>..]&, p: Pt, offset_abs: U256) {
    out.push(if (p.y.d[0] & 1) == 1 { 3 } else { 2 });
    push_u256_be_range(out, p.x, 0, 32);
    push_u256_be_range(out, offset_abs, 12, 20);
}

// Registro tamed, 34 bytes: LSB de X (14) + escalar absoluto (20).
fn push_tamed_rec(out: u8[>..]&, p: Pt, scalar_abs: U256) {
    push_u256_be_range(out, p.x, 18, 14);
    push_u256_be_range(out, scalar_abs, 12, 20);
}

// ---- CLI -------------------------------------------------------------------

fn print_help() {
    print("Kangaroo Goose v0.1 - coletor de pontos distintos (CPU)");
    print("Uso:");
    print("  kangaroo -target <ponto compacto hex> -range <bits> -mp <bits> [opcoes]");
    print("Opcoes:");
    print("  -mode <wild|tamed|both>  padrao: both");
    print("  -dp <bits>               padrao: 25 (valido 1..32)");
    print("  -range <bits>            obrigatorio (valido 32..160)");
    print("  -mp <bits>               padrao: = range (valido 1..159)");
    print("                           (mp2 = mp1, a nao ser que especificado)");
    print("  -half <0|1>              padrao: 1");
    print("  -tamed <bits>            padrao: 157 (half on) ou 158 (half off)");
    print("  -wild <bits>             padrao: 156 (half on) ou 157 (half off)");
    print("  -save <segundos>         padrao: 300");
    print("  -seed <n>                padrao: aleatorio a cada execucao");
    print("                           (u64, 0..18446744073709551615,");
    print("                           aceita 0x... hex; a seed determina");
    print("                           os saltos E as posicoes iniciais)");
    print("  -threads <n>             padrao: hardware_threads()");
    print("  -time <segundos>         padrao: 0 (sem limite, ate Ctrl-C)");
    print("  -target <hex>            obrigatorio: 02/03 + X (66 chars)");
    print("                           ou 04 + X + Y (130 chars)");
    print("  -test                    roda os testes de referencia e sai");
    print("  -help                    mostra esta ajuda e sai");
    print("Exemplo:");
    print("  kangaroo -mode both -dp 25 -range 140 -mp 144 -half 1 -target 031f6a332d3c5c4f2de2378c012f429cd109ba07d69690c6c701b6bb87860d6640");
    print("O programa so coleta pontos distintos (DPs). Nao verifica");
    print("colisao e nao reconstrói a chave k.");
}

fn fail(msg: const u8[:]) {
    print("erro: ", msg);
    exit(1);
}

fn parse_seed(v: u8[:]) -> u64 {
    var n: u64 = 0;
    var ok = false;
    if v.len >= 2 && v[0] == '0' && (v[1] == 'x' || v[1] == 'X') {
        n, ok = parse_uint(v[2..], 16);
    } else {
        n, ok = parse_uint(v, 10);
    }
    if !ok {
        print("erro: valor invalido para -seed: ", v,
              " (use 0..18446744073709551615, ou 0x... hex)");
        exit(1);
    }
    return n;
}

fn parse_opt_int(v: u8[:], name: u8[:]) -> i64 {
    let n, ok = parse_int(v);
    if !ok {
        print("erro: valor invalido para -", name, ": ", v);
        exit(1);
    }
    return n;
}

fn buf_eq(a: const u8[:], b: const u8[:]) -> bool {
    if a.len != b.len { return false; }
    for i in a.len {
        if a[i] != b[i] { return false; }
    }
    return true;
}

fn report(cond: bool, name: const u8[:], passed: i64&, total: i64&) {
    total++;
    if cond {
        passed++;
        print("PASS - ", name);
    } else {
        print("FAIL - ", name);
    }
}

// ---- testes de referencia ----------------------------------------------------
// O exemplo p140 da ESPEC secao 3, com valores fixos (independente
// da linha de comando): RANGE 140, mp 144, half 1, target p140.
// Mais: 2G, 3G, o tratamento com range 160 / half off, G' com mp 144,
// e sanidades da aritmetica (inverso e (p-1)^2 = 1).
fn run_tests() -> i64, i64 {
    var passed: i64 = 0;
    var total: i64 = 0;
    print("test: exemplo de referencia p140 (RANGE 140, mp 144, half 1)");

    let p140, ok140 = decompress("031f6a332d3c5c4f2de2378c012f429cd109ba07d69690c6c701b6bb87860d6640");
    report(ok140, "decompress p140", passed, total);
    let p2, treated = treat_target(p140, 140, 1);

    var b: u8[>..] = [];
    pt_compact(b, p2);
    report(buf_eq(b, "036700009d29ca55baf1044631a38c1f846cb21a509b957c33dc90e70a88762298"),
           "P2 compacto", passed, total);

    b.clear();
    u256_hex(b, treated.x);
    // O X tratado tem 63 digitos hex significativos (nibble alto 0);
    // u256_hex sempre escreve 64 digitos, com o zero a esquerda.
    report(buf_eq(b, "0e55d405d3acfd3a06adc8b865edd0673cacd737680cf7b72ff68929bddfc4e5"),
           "tratado X", passed, total);

    b.clear();
    u256_hex(b, treated.y);
    report(buf_eq(b, "ac39ffe2c53087eeb66678935bdd115342e1f9b03e2195009e7cf42dcfdaf338"),
           "tratado Y", passed, total);

    let g = gen_pt();
    let two_g = scalar_mul_pt(u256_from_u64(2), g);
    b.clear();
    pt_compact(b, two_g);
    report(buf_eq(b, "02c6047f9441ed7d6d3045406e95c07cd85c778e4b8cef3ca7abac09b95c709ee5"),
           "2G compacto", passed, total);

    let three_g = scalar_mul_pt(u256_from_u64(3), g);
    b.clear();
    pt_compact(b, three_g);
    report(buf_eq(b, "02f9308a019258c31049344f85f89d5229b531c845836f99b08601f113bce036f9"),
           "3G compacto", passed, total);

    // range 160, half off: multiplier1 = 1, sem divisao. Alvo 2G.
    let p2b, treatedb = treat_target(two_g, 160, 0);
    b.clear();
    pt_compact(b, treatedb);
    report(buf_eq(b, "03d348ca16886e01a5f68a8a350e7380da7f4dbdcc6285a38770ef74bd19f3c24a"),
           "tratado range 160 half off (alvo 2G)", passed, total);

    // G' com mp 144: G duplicado 16 vezes.
    let gp = pt_double_n(g, 160 - 144);
    b.clear();
    pt_compact(b, gp);
    report(buf_eq(b, "03363d90d447b00c9c99ceac05b6262ee053441c7e55552ffe526bad8f83ff4640"),
           "G' mp 144 compacto", passed, total);

    // (p-1)^2 mod p = 1.
    let pm1, brw = u256_sub(field_p(), u256_one());
    report(u256_eq(fp_mul(pm1, pm1), u256_one()), "(p-1)^2 = 1", passed, total);

    // a * a^(-1) = 1, com a = G.x.
    let gx = gen_x();
    report(u256_eq(fp_mul(gx, fp_inv(gx)), u256_one()), "G.x * inv(G.x) = 1",
           passed, total);

    // fp_mul (u64, mul_wide) == fp_mul_u32 (referencia) em varios
    // valores, incluindo extremos (p-1, G.x, G.y) e iterados.
    var mul_ok = true;
    let mvals: U256[6] = [u256_from_u64(2), u256_from_u64(123456789),
        gen_x(), gen_y(), pm1, treated.x];
    for i in 6 {
        for j in 6 {
            if !u256_eq(fp_mul(mvals[i], mvals[j]),
                        fp_mul_u32(mvals[i], mvals[j])) { mul_ok = false; }
        }
    }
    var acc = gen_x();
    var acc32 = gen_x();
    for i in 20 {
        acc = fp_mul(acc, gen_y());
        acc32 = fp_mul_u32(acc32, gen_y());
    }
    if !u256_eq(acc, acc32) { mul_ok = false; }
    report(mul_ok, "fp_mul u64 == fp_mul_u32", passed, total);

    // Inversao binaria == Fermat, em varios valores, e a*inv_bin = 1.
    // (fp_inv ja e a binaria; fp_inv_fermat e a referencia.)
    var inv_ok = true;
    let vals: U256[6] = [u256_from_u64(2), u256_from_u64(3),
        u256_from_u64(123456789), gen_x(), pm1, treated.x];
    // DRS62 == binaria nos mesmos valores.
    var drs_ok = true;
    for i in 6 {
        if !u256_eq(fp_inv_drs62(vals[i]), fp_inv_bin(vals[i])) { drs_ok = false; }
    }
    report(drs_ok, "inv DRS62 == binaria", passed, total);
    for i in 6 {
        let a = vals[i];
        let ib = fp_inv_bin(a);
        let f = fp_inv_fermat(a);
        if !u256_eq(ib, f) { inv_ok = false; }
        if !u256_eq(fp_mul(a, ib), u256_one()) { inv_ok = false; }
    }
    report(inv_ok, "inv binaria == Fermat (2,3,123456789,G.x,p-1,tratado)",
           passed, total);

    // Descomprimir o proprio G devolve G.
    let gd, okg = decompress("0279be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798");
    report(okg && u256_eq(gd.x, gx) && u256_eq(gd.y, gen_y()),
           "decompress G", passed, total);

    return passed, total;
}

// ---- main --------------------------------------------------------------------

// ---- Etapa 4: multi-thread, saltos JLP, 256 cangurus ---------------------
// Trabalho de um worker: tudo o que ele precisa, copiado por valor
// no thread_spawn (o Goose nao compartilha memoria entre threads).
struct WalkJob {
    jump_pts: Pt[256],
    jump_dists: U256[256],
    treated: Pt,
    gp: Pt,
    tamed_lim: U256,
    wild_lim: U256,
    tamed_exp: i64,
    wild_exp: i64,
    mult2_exp: i64,
    dp: i64,
    tame_cnt: i64,
    pos_cnt: i64,
    neg_cnt: i64,
    time_s: i64,
    seed: u64,
    thread_id: i64,
    resume: bool,
    resume_kangs: Kang[256],
    resume_srng: u64,
    save_s: i64,
}

// Um ponto distinto encontrado por um worker, enviado a main.
struct DpRec { kind: i64, pt: Pt, dist: U256 }

// Resumo de um worker ao terminar.
struct WorkerDone { ops: i64 }

// Progresso parcial de um worker: ops desde o ultimo Progress.
struct Progress { ops: i64 }

// Reinicia um canguru com uma nova posicao aleatoria dentro do
// limite do seu tipo (tame: [0, tamed'); wild: [0, wild') a
// partir do ponto tratado, somando ou subtraindo).
fn restart_kang(k: Kang&, srng: rng&, treated: Pt, gp: Pt,
                tamed_exp: i64, wild_exp: i64) {
    let lim_exp = if k.kind == 0 { tamed_exp } else { wild_exp };
    var ndist = rand_u256_bits(srng, lim_exp);
    if u256_is_zero(ndist) { ndist = u256_one(); }
    k.dist = ndist;
    if k.kind == 0 {
        k.pt = scalar_mul_pt(ndist, gp);
    } else {
        let off_pt = scalar_mul_pt(ndist, gp);
        if k.kind == 1 {
            k.pt = pt_add(treated, off_pt);
        } else {
            k.pt = pt_add(treated, pt_neg(off_pt));
        }
    }
}

thread_fn walk_worker(job: WalkJob) {
    let total_kangs = job.tame_cnt + job.pos_cnt + job.neg_cnt;
    var kangs: Kang[256] = [default<Kang>(); 256];
    var srng: rng;
    if job.resume {
        // Resume: cangurus e estado do sorteio vindos do checkpoint.
        for i in total_kangs {
            kangs[i] = job.resume_kangs[i];
        }
        srng = rng { job.resume_srng };
    } else {
        // Seed propria por thread: seed + 1 + thread_id * 7919, para
        // as posicoes iniciais nao se repetirem entre threads.
        srng = rng { job.seed + 1 + (job.thread_id as u64) * 7919 };
        for i in total_kangs {
            var k .= kangs[i];
            if i < job.tame_cnt {
                k.kind = 0;
            } else if i < job.tame_cnt + job.pos_cnt {
                k.kind = 1;
            } else {
                k.kind = 2;
            }
            restart_kang(k, srng, job.treated, job.gp,
                         job.tamed_exp, job.wild_exp);
        }
    }
    // Anel com os ultimos 64 DPs deste worker, para detectar
    // canguru duplicado no mesmo rebanho (ver secao 4 do ETAPA4).
    var dp_seen_x: U256[64] = [default<U256>(); 64];
    var dp_seen_kind: i64[64] = [-1; 64];
    var dp_seen_idx: i64 = 0;
    var ops: i64 = 0;
    var last_reported_ops: i64 = 0;
    var rounds: i64 = 0;
    var last_state_ns = clock_ns();
    var state_round: i64 = 0;
    let start_ns = clock_ns();
    while true {
        let now_ns = clock_ns();
        if job.time_s > 0 && (now_ns - start_ns) >= job.time_s * 1000000000 {
            break;
        }
        rounds++;
        var dxs: U256[256] = [default<U256>(); 256];
        var dys: U256[256] = [default<U256>(); 256];
        var prods: U256[256] = [default<U256>(); 256];
        var idxs: i64[256] = [0; 256];
        var jds: U256[256] = [default<U256>(); 256];
        var new_pts: Pt[256] = [default<Pt>(); 256];
        var bad_dx = false;
        for i in total_kangs {
            var k .= kangs[i];
            let idx = (k.pt.x.d[0] & 255) as! i64;
            idxs[i] = idx;
            let jp = job.jump_pts[idx];
            jds[i] = job.jump_dists[idx];
            let dx = fp_sub(jp.x, k.pt.x);
            var dy: U256;
            if k.kind == 2 {
                dy = fp_sub(fp_neg(jp.y), k.pt.y);
            } else {
                dy = fp_sub(jp.y, k.pt.y);
            }
            if u256_is_zero(dx) { bad_dx = true; }
            dxs[i] = dx;
            dys[i] = dy;
        }
        if bad_dx {
            // Caminho lento (dx = 0, prob. ~2^-256): soma afim
            // direta por canguru, sem deteccao de duplicado.
            for i in total_kangs {
                var k .= kangs[i];
                let jp = job.jump_pts[idxs[i]];
                let jd = jds[i];
                var np: Pt;
                if k.kind == 2 {
                    np = pt_add(k.pt, pt_neg(jp));
                } else {
                    np = pt_add(k.pt, jp);
                }
                let nd, _cc = u256_add(k.dist, jd);
                k.dist = nd;
                k.pt = np;
                ops++;
                if is_dp(np.x, job.dp) {
                    let abs = u256_shl(nd, job.mult2_exp);
                    let rec = DpRec { k.kind, np, abs };
                    while !qput(rec) { sleep_ms(1); }
                }
                let lim = if k.kind == 0 { job.tamed_lim } else { job.wild_lim };
                if u256_cmp(k.dist, lim) >= 0 {
                    restart_kang(k, srng, job.treated, job.gp,
                                 job.tamed_exp, job.wild_exp);
                }
            }
            continue;
        }
        prods[0] = dxs[0];
        for i in 1..total_kangs {
            prods[i] = fp_mul(prods[i - 1], dxs[i]);
        }
        var inv_total = fp_inv(prods[total_kangs - 1]);
        var bi = total_kangs;
        while bi > 0 {
            bi--;
            let inv_dx = if bi == 0 { inv_total } else {
                fp_mul(inv_total, prods[bi - 1])
            };
            inv_total = fp_mul(inv_total, dxs[bi]);
            let lam = fp_mul(dys[bi], inv_dx);
            let jp = job.jump_pts[idxs[bi]];
            let x3 = fp_sub(fp_sub(fp_sq(lam), kangs[bi].pt.x), jp.x);
            let y3 = fp_sub(fp_mul(lam, fp_sub(kangs[bi].pt.x, x3)),
                            kangs[bi].pt.y);
            new_pts[bi] = Pt { x3, y3, false };
        }
        for i in total_kangs {
            var k .= kangs[i];
            let np = new_pts[i];
            let nd, _cc = u256_add(k.dist, jds[i]);
            k.dist = nd;
            k.pt = np;
            ops++;
            if is_dp(np.x, job.dp) {
                // Duplicado no mesmo rebanho? Dois cangurus do
                // mesmo tipo no mesmo ponto seguem a mesma cadeia
                // para sempre; reinicia um deles e nao salva o DP.
                var dup = false;
                for s in 64 {
                    if dp_seen_kind[s] == k.kind &&
                       u256_eq(dp_seen_x[s], np.x) { dup = true; break; }
                }
                if dup {
                    restart_kang(k, srng, job.treated, job.gp,
                                 job.tamed_exp, job.wild_exp);
                    continue;
                }
                dp_seen_x[dp_seen_idx] = np.x;
                dp_seen_kind[dp_seen_idx] = k.kind;
                dp_seen_idx = (dp_seen_idx + 1) % 64;
                let abs = u256_shl(nd, job.mult2_exp);
                let rec = DpRec { k.kind, np, abs };
                while !qput(rec) { sleep_ms(1); }
            }
            let lim = if k.kind == 0 { job.tamed_lim } else { job.wild_lim };
            if u256_cmp(k.dist, lim) >= 0 {
                restart_kang(k, srng, job.treated, job.gp,
                             job.tamed_exp, job.wild_exp);
            }
        }
        if rounds % 1024 == 0 {
            qput(Progress { ops - last_reported_ops });
            last_reported_ops = ops;
        }
        // Checkpoint: envia o estado a cada -save segundos.
        let now2 = clock_ns();
        if job.save_s > 0 && (now2 - last_state_ns) >= job.save_s * 1000000000 {
            state_round++;
            last_state_ns = now2;
            let srec = StateRec { job.thread_id, state_round, srng.s, kangs, ops };
            while !qput(srec) { sleep_ms(1); }
        }
    }
    // Estado final, antes de avisar que terminou.
    state_round++;
    let srec = StateRec { job.thread_id, state_round, srng.s, kangs, ops };
    while !qput(srec) { sleep_ms(1); }
    qput(Progress { ops - last_reported_ops });
    qput(WorkerDone { ops });
}


// ---- Etapa 5: checkpoint / resume ---------------------------------------
// Estado de um worker, enviado a main a cada -save e no fim.
struct StateRec {
    thread_id: i64,
    round: i64,
    srng: u64,
    kangs: Kang[256],
    ops: i64,
}

// Estado completo de uma run, salvo em kangaroo.state.
// kangs: 256 cangurus por thread, thread th em [th*256, th*256+256).
struct SavedState {
    mode_code: i64, dp: i64, range: i64, mp: i64, half: i64,
    tamed: i64, wild: i64, save: i64, seed: u64, threads: i64,
    target: Pt, treated: Pt, gp: Pt,
    mult1_exp: i64, mult2_exp: i64, tamed_exp: i64, wild_exp: i64,
    jump_bit: i64, tame_cnt: i64, pos_cnt: i64, neg_cnt: i64,
    jump_dists: U256[256], jump_pts: Pt[256],
    srng: u64[64], kangs: Kang[16384],
    ops: i64, cnt_tamed: i64, cnt_pos: i64, cnt_neg: i64,
    elapsed_ns: i64,
}

// Serializacao big-endian para o arquivo de estado.
fn push_u64_be(out: u8[>..]&, v: u64) {
    for i in 8 {
        out.push((v >> (56 - 8 * i)) as! u8);
    }
}
fn push_i64_be(out: u8[>..]&, v: i64) { push_u64_be(out, v as u64); }
fn push_u256_be(out: u8[>..]&, v: U256) {
    for i in 4 { push_u64_be(out, v.d[3 - i]); }
}
fn push_pt_be(out: u8[>..]&, p: Pt) {
    push_u256_be(out, p.x);
    push_u256_be(out, p.y);
}
fn push_kang_be(out: u8[>..]&, k: Kang) {
    push_i64_be(out, k.kind);
    push_u256_be(out, k.dist);
    push_pt_be(out, k.pt);
}
fn rd_u64_be(buf: const u8[:], pos: i64&) -> u64 {
    var v: u64 = 0;
    for i in 8 {
        v = (v << 8) | buf[pos];
        pos++;
    }
    return v;
}
fn rd_i64_be(buf: const u8[:], pos: i64&) -> i64 {
    return rd_u64_be(buf, pos) as i64;
}
fn rd_u256_be(buf: const u8[:], pos: i64&) -> U256 {
    var d: u64[4] = [0, 0, 0, 0];
    for i in 4 { d[3 - i] = rd_u64_be(buf, pos); }
    return U256 { d };
}
fn rd_pt_be(buf: const u8[:], pos: i64&) -> Pt {
    let x = rd_u256_be(buf, pos);
    let y = rd_u256_be(buf, pos);
    return Pt { x, y, false };
}
fn rd_kang_be(buf: const u8[:], pos: i64&) -> Kang {
    let kind = rd_i64_be(buf, pos);
    let dist = rd_u256_be(buf, pos);
    let pt = rd_pt_be(buf, pos);
    return Kang { pt, dist, kind };
}

fn mode_code_of(mode: const u8[:]) -> i64 {
    if mode == "tamed" { return 0; }
    if mode == "wild" { return 1; }
    return 2;
}
fn mode_of_code(code: i64) -> const u8[:] {
    if code == 0 { return "tamed"; }
    if code == 1 { return "wild"; }
    return "both";
}

// Grava o estado completo, de forma atomica (o arquivo antigo
// so e trocado quando o novo esta inteiro no disco).
fn write_state(st: SavedState) -> bool {
    var out: u8[>..] = [];
    let magic: const u8[:] = "KANGST01";
    for i in 8 { out.push(magic[i]); }
    push_u64_be(out, 1);
    push_i64_be(out, st.mode_code);
    push_i64_be(out, st.dp);
    push_i64_be(out, st.range);
    push_i64_be(out, st.mp);
    push_i64_be(out, st.half);
    push_i64_be(out, st.tamed);
    push_i64_be(out, st.wild);
    push_i64_be(out, st.save);
    push_u64_be(out, st.seed);
    push_i64_be(out, st.threads);
    push_pt_be(out, st.target);
    push_pt_be(out, st.treated);
    push_pt_be(out, st.gp);
    push_i64_be(out, st.mult1_exp);
    push_i64_be(out, st.mult2_exp);
    push_i64_be(out, st.tamed_exp);
    push_i64_be(out, st.wild_exp);
    push_i64_be(out, st.jump_bit);
    push_i64_be(out, st.tame_cnt);
    push_i64_be(out, st.pos_cnt);
    push_i64_be(out, st.neg_cnt);
    for i in 256 { push_u256_be(out, st.jump_dists[i]); }
    for i in 256 { push_pt_be(out, st.jump_pts[i]); }
    for th in 64 { push_u64_be(out, st.srng[th]); }
    for i in 16384 { push_kang_be(out, st.kangs[i]); }
    push_i64_be(out, st.ops);
    push_i64_be(out, st.cnt_tamed);
    push_i64_be(out, st.cnt_pos);
    push_i64_be(out, st.cnt_neg);
    push_i64_be(out, st.elapsed_ns);
    return write_file_atomic("kangaroo.state", out);
}

fn load_state(path: const u8[:]) -> SavedState, bool {
    var buf: u8[>..] = [];
    if !read_file(path, buf) { return default<SavedState>(), false; }
    // Tamanho exato esperado: 16 (cabecalho) + 18*8 (params:
    // 10 antes dos pontos + 8 depois) + 3*64 (pontos) +
    // 256*32 (dists) + 256*64 (jump pts) + 64*8 (srng) +
    // 16384*104 (cangurus) + 5*8 (contadores).
    let expect: i64 = 16 + 18 * 8 + 3 * 64 + 256 * 32 + 256 * 64 +
                      64 * 8 + 16384 * 104 + 5 * 8;
    if buf.len != expect { return default<SavedState>(), false; }
    var pos: i64 = 0;
    let magic: const u8[:] = "KANGST01";
    for i in 8 {
        if buf[i] != magic[i] { return default<SavedState>(), false; }
    }
    pos = 8;
    let ver = rd_u64_be(buf, pos);
    if ver != 1 { return default<SavedState>(), false; }
    var st = default<SavedState>();
    st.mode_code = rd_i64_be(buf, pos);
    st.dp = rd_i64_be(buf, pos);
    st.range = rd_i64_be(buf, pos);
    st.mp = rd_i64_be(buf, pos);
    st.half = rd_i64_be(buf, pos);
    st.tamed = rd_i64_be(buf, pos);
    st.wild = rd_i64_be(buf, pos);
    st.save = rd_i64_be(buf, pos);
    st.seed = rd_u64_be(buf, pos);
    st.threads = rd_i64_be(buf, pos);
    st.target = rd_pt_be(buf, pos);
    st.treated = rd_pt_be(buf, pos);
    st.gp = rd_pt_be(buf, pos);
    st.mult1_exp = rd_i64_be(buf, pos);
    st.mult2_exp = rd_i64_be(buf, pos);
    st.tamed_exp = rd_i64_be(buf, pos);
    st.wild_exp = rd_i64_be(buf, pos);
    st.jump_bit = rd_i64_be(buf, pos);
    st.tame_cnt = rd_i64_be(buf, pos);
    st.pos_cnt = rd_i64_be(buf, pos);
    st.neg_cnt = rd_i64_be(buf, pos);
    for i in 256 { st.jump_dists[i] = rd_u256_be(buf, pos); }
    for i in 256 { st.jump_pts[i] = rd_pt_be(buf, pos); }
    for th in 64 { st.srng[th] = rd_u64_be(buf, pos); }
    for i in 16384 { st.kangs[i] = rd_kang_be(buf, pos); }
    st.ops = rd_i64_be(buf, pos);
    st.cnt_tamed = rd_i64_be(buf, pos);
    st.cnt_pos = rd_i64_be(buf, pos);
    st.cnt_neg = rd_i64_be(buf, pos);
    st.elapsed_ns = rd_i64_be(buf, pos);
    if pos != buf.len { return default<SavedState>(), false; }
    return st, true;
}


// Monta o estado a gravar a partir dos parametros da run, da
// tabela de saltos e dos ultimos StateRecs dos workers.
fn make_state(mode: const u8[:], dp: i64, range: i64, mp: i64, half: i64,
              tamed: i64, wild: i64, save: i64, seed: u64, threads: i64,
              target: Pt, treated: Pt, gp: Pt,
              mult1_exp: i64, mult2_exp: i64, tamed_exp: i64, wild_exp: i64,
              jump_bit: i64, tame_cnt: i64, pos_cnt: i64, neg_cnt: i64,
              jump_dists: U256[256], jump_pts: Pt[256],
              recs: StateRec[64], ops: i64, cnt_tamed: i64, cnt_pos: i64,
              cnt_neg: i64, elapsed_ns: i64) -> SavedState {
    var st = default<SavedState>();
    st.mode_code = mode_code_of(mode);
    st.dp = dp;
    st.range = range;
    st.mp = mp;
    st.half = half;
    st.tamed = tamed;
    st.wild = wild;
    st.save = save;
    st.seed = seed;
    st.threads = threads;
    st.target = target;
    st.treated = treated;
    st.gp = gp;
    st.mult1_exp = mult1_exp;
    st.mult2_exp = mult2_exp;
    st.tamed_exp = tamed_exp;
    st.wild_exp = wild_exp;
    st.jump_bit = jump_bit;
    st.tame_cnt = tame_cnt;
    st.pos_cnt = pos_cnt;
    st.neg_cnt = neg_cnt;
    st.jump_dists = jump_dists;
    st.jump_pts = jump_pts;
    for th in threads {
        st.srng[th] = recs[th].srng;
        for i in 256 {
            st.kangs[th * 256 + i] = recs[th].kangs[i];
        }
    }
    st.ops = ops;
    st.cnt_tamed = cnt_tamed;
    st.cnt_pos = cnt_pos;
    st.cnt_neg = cnt_neg;
    st.elapsed_ns = elapsed_ns;
    return st;
}

fn main() {
    let argv = args();
    var mode: const u8[:] = "both";
    var mode_set = false;
    var dp: i64 = 25;
    var range: i64 = -1;
    var mp: i64 = -1;
    var half: i64 = 1;
    var tamed: i64 = -1;
    var wild: i64 = -1;
    var save: i64 = 300;
    var save_set = false;
    var seed: u64 = 0;
    var seed_set = false;
    var threads: i64 = -1;
    var threads_set = false;
    var time: i64 = 0;
    var target: const u8[:] = "";
    var target_set = false;
    var resume_path: const u8[:] = "";
    var resume_set = false;
    var test = false;

    var i = 1;
    while i < argv.len {
        let a = argv[i];
        var name: u8[:] = a;
        if a.len >= 2 && a[0] == '-' && a[1] == '-' {
            name = a[2..];
        } else if a.len >= 1 && a[0] == '-' {
            name = a[1..];
        } else {
            print("erro: argumento desconhecido: ", a);
            exit(1);
        }
        if name == "help" { print_help(); return; }
        if name == "test" { test = true; i++; continue; }
        if i + 1 >= argv.len {
            print("erro: falta valor para -", name);
            exit(1);
        }
        let v = argv[i + 1];
        if name == "mode" {
            if v != "wild" && v != "tamed" && v != "both" {
                print("erro: -mode invalido: ", v, " (use wild, tamed ou both)");
                exit(1);
            }
            mode = v;
            mode_set = true;
        } else if name == "target" {
            target = v;
            target_set = true;
        } else if name == "range" {
            range = parse_opt_int(v, name);
        } else if name == "mp" {
            mp = parse_opt_int(v, name);
        } else if name == "dp" {
            dp = parse_opt_int(v, name);
        } else if name == "half" {
            half = parse_opt_int(v, name);
        } else if name == "tamed" {
            tamed = parse_opt_int(v, name);
        } else if name == "wild" {
            wild = parse_opt_int(v, name);
        } else if name == "save" {
            save = parse_opt_int(v, name);
            save_set = true;
        } else if name == "seed" {
            seed = parse_seed(v);
            seed_set = true;
        } else if name == "threads" {
            threads = parse_opt_int(v, name);
            threads_set = true;
        } else if name == "resume" {
            resume_path = v;
            resume_set = true;
        } else if name == "time" {
            time = parse_opt_int(v, name);
        } else {
            print("erro: opcao desconhecida: -", name);
            exit(1);
        }
        i += 2;
    }

    // No modo de teste, os parametros que faltarem usam o exemplo
    // de referencia p140 como padrao (mp 144, especificado).
    if test {
        if !target_set {
            target = "031f6a332d3c5c4f2de2378c012f429cd109ba07d69690c6c701b6bb87860d6640";
            target_set = true;
        }
        if range == -1 { range = 140; }
        if mp == -1 { mp = 144; }
    }

    // Resume: carrega o checkpoint e adota os parametros dele.
    // Parametro passado na linha de comando que divergir do
    // checkpoint e erro, em vez de misturar as duas runs.
    var st = default<SavedState>();
    var st_ok = false;
    if resume_set {
        let s, ok = load_state(resume_path);
        if !ok {
            fail("nao consegui ler o checkpoint (arquivo invalido, incompleto ou de outra versao)");
        }
        st = s;
        st_ok = true;
        if mode_set && mode != mode_of_code(st.mode_code) {
            fail("resume: -mode diferente do checkpoint");
        }
        if range != -1 && range != st.range {
            fail("resume: -range diferente do checkpoint");
        }
        if mp != -1 && mp != st.mp {
            fail("resume: -mp diferente do checkpoint");
        }
        if dp != 25 && dp != st.dp {
            fail("resume: -dp diferente do checkpoint");
        }
        if half != 1 && half != st.half {
            fail("resume: -half diferente do checkpoint");
        }
        if tamed != -1 && tamed != st.tamed {
            fail("resume: -tamed diferente do checkpoint");
        }
        if wild != -1 && wild != st.wild {
            fail("resume: -wild diferente do checkpoint");
        }
        if seed_set && seed != st.seed {
            fail("resume: -seed diferente do checkpoint");
        }
        if threads_set && threads != st.threads {
            fail("resume: -threads diferente do checkpoint");
        }
        seed_set = true;
        mode = mode_of_code(st.mode_code);
        dp = st.dp;
        range = st.range;
        mp = st.mp;
        half = st.half;
        tamed = st.tamed;
        wild = st.wild;
        seed = st.seed;
        threads = st.threads;
        if !save_set { save = st.save; }
        target_set = true;
    }

    if !target_set { fail("falta -target (obrigatorio)"); }
    if range == -1 { fail("falta -range (obrigatorio)"); }
    if range < 32 || range > 160 {
        fail("range fora da faixa valida (32..160)");
    }
    // mp opcional: padrao mp = range (mp2 = mp1).
    if mp == -1 { mp = range; }
    if mp < 1 || mp > 159 {
        fail("mp fora da faixa valida (1..159)");
    }
    if dp < 1 || dp > 32 {
        fail("dp fora da faixa valida (1..32)");
    }
    if half != 0 && half != 1 {
        fail("half invalido (use 0 ou 1)");
    }
    if tamed == -1 {
        tamed = if half == 1 { 157 } else { 158 };
    }
    if wild == -1 {
        wild = if half == 1 { 156 } else { 157 };
    }
    if tamed < 1 || tamed > 160 {
        fail("tamed fora da faixa valida (1..160)");
    }
    if wild < 1 || wild > 160 {
        fail("wild fora da faixa valida (1..160)");
    }
    if save < 0 {
        fail("save invalido (use 0 ou mais segundos)");
    }
    if threads == -1 { threads = hardware_threads(); }
    if threads < 1 {
        fail("threads invalido (use 1 ou mais)");
    }
    if threads > 64 {
        fail("threads invalido (maximo 64)");
    }
    if time < 0 {
        fail("time invalido (use 0 ou mais segundos)");
    }
    // Seed: aleatoria a cada execucao por padrao; -seed reproduz.
    if !seed_set { seed = random_seed(); }

    var target_pt: Pt;
    var treated: Pt;
    var gp: Pt;
    var mult1_exp: i64;
    var mult2_exp: i64;
    if st_ok {
        // Resume: ponto original, ponto tratado e G' do checkpoint.
        target_pt = st.target;
        treated = st.treated;
        gp = st.gp;
        mult1_exp = st.mult1_exp;
        mult2_exp = st.mult2_exp;
    } else {
        let tp, ok = decompress(target);
        if !ok {
            fail("target invalido (nao e um ponto compacto valido)");
        }
        target_pt = tp;
        // Tratamento do alvo (ESPEC secao 3).
        mult1_exp = 160 - range;
        mult2_exp = 160 - mp;
        let p2, tr = treat_target(target_pt, range, half);
        treated = tr;
        gp = pt_double_n(gen_pt(), mult2_exp);
    }
    let mult1 = u256_pow2(mult1_exp);
    let mult2 = u256_pow2(mult2_exp);

    // Configuracao (ESPEC secao 7): todas as configuracoes, ASCII puro.
    print("Kangaroo Goose v0.1 - coletor de pontos distintos (CPU)");
    print("mode: ", mode);
    print("dp: ", dp);
    print("range: ", range);
    print("mp: ", mp);
    print("half: ", half);
    if st_ok {
        var tb: u8[>..] = [];
        pt_compact(tb, st.target);
        print("target: ", tb);
    } else {
        print("target: ", target);
    }
    var b: u8[>..] = [];
    u256_hex(b, mult1);
    print("multiplier1: 2^", mult1_exp, " (0x", b, ")");
    b.clear();
    u256_hex(b, mult2);
    print("multiplier2: 2^", mult2_exp, " (0x", b, ")");
    print("KC: 0xC000000000000000000000000000000000000000");
    b.clear();
    pt_compact(b, treated);
    print("treated point: ", b);
    b.clear();
    pt_compact(b, gp);
    print("G': ", b);
    print("tamed limit: 2^", tamed);
    print("wild limit: 2^", wild, " (cada sentido)");
    print("save: ", save, " s");
    print("seed: ", seed);
    print("threads: ", threads);
    if time == 0 {
        print("time: 0 (sem limite)");
    } else {
        print("time: ", time, " s");
    }
    print("files: wild_neg.bin, wild_pos.bin, tamed.bin");
    print("state: kangaroo.state");
    if st_ok {
        print("resume: checkpoint (ops ", st.ops, ", DPs tamed ", st.cnt_tamed,
              ", wild_pos ", st.cnt_pos, ", wild_neg ", st.cnt_neg,
              ", decorrido ", st.elapsed_ns / 1000000000, "s)");
        print("time: ", time, " s (adicional)");
    }

    if test {
        let passed, total = run_tests();
        print("test: ", passed, "/", total, " PASS");
        if passed != total { exit(1); }
        return;
    }

    // ---- Etapa 4: walk multi-thread ------------------------------------
    // Limites em unidades de G': tamed' = 2^tamed / multiplier2, etc.
    let tamed_exp = tamed - mult2_exp;
    let wild_exp = wild - mult2_exp;
    let tamed_lim = if tamed_exp > 0 { u256_pow2(tamed_exp) } else { u256_one() };
    let wild_lim = if wild_exp > 0 { u256_pow2(wild_exp) } else { u256_one() };
    print("tamed limit (G'): 2^", tamed_exp);
    print("wild limit (G'): 2^", wild_exp);

    // Tabela de saltos, estilo JLP (ANALISE-JLP secao 2, ETAPA4):
    // 256 saltos, cada um uniforme em [0, 2^jumpBit), sem paridade
    // forcada. jumpBit vem da largura efetiva do intervalo em G':
    // half on: 2^(mp-2), jumpBit = (mp-2)/2 + 1;
    // half off: 2^(mp-1), jumpBit = (mp-1)/2 + 1.
    // A media alvo e 2^(jumpBit-1) = sqrt da largura efetiva.
    // Retry: aceita a tabela se a media estiver a +-10% do alvo,
    // ate 100 tentativas; senao usa a ultima sorteada.
    var jump_pts: Pt[256] = [default<Pt>(); 256];
    var jump_dists: U256[256] = [default<U256>(); 256];
    var jump_bit: i64;
    if st_ok {
        // Resume: tabela salva direto no checkpoint, sem gerar de novo.
        jump_pts = st.jump_pts;
        jump_dists = st.jump_dists;
        jump_bit = st.jump_bit;
        print("jump1: 256 saltos, jumpBit ", jump_bit, " (do checkpoint)");
    } else {
        let eff_bits = if half == 1 { mp - 2 } else { mp - 1 };
        jump_bit = eff_bits / 2 + 1;
        var jrng = rng { seed };
        var attempt: i64 = 0;
        var mean_f: f64 = 0;
        var accepted = false;
        while attempt < 100 {
            attempt++;
            var sum_f: f64 = 0;
            for i in 256 {
                var d = rand_u256_bits(jrng, jump_bit);
                if u256_is_zero(d) { d = u256_one(); }
                jump_dists[i] = d;
                sum_f += (d.d[0]) +
                         (d.d[1]) * 18446744073709551616.0;
            }
            mean_f = sum_f / 256.0;
            var target_f: f64 = 1.0;
            for i in jump_bit - 1 { target_f = target_f * 2.0; }
            if mean_f >= target_f * 0.9 && mean_f <= target_f * 1.1 {
                accepted = true;
                break;
            }
        }
        for i in 256 {
            jump_pts[i] = scalar_mul_pt(jump_dists[i], gp);
        }
        print("jump1: 256 saltos, jumpBit ", jump_bit,
              ", media ", mean_f, ", tentativa ", attempt,
              if accepted { " (aceita)" } else { " (nao aceita, usando a ultima)" });
    }
    print("kangaroos: 256 por thread, v4.0 (batch inversion 256 + DRS62 + fp_mul u64)");

    // Cangurus por thread: tamed: todos tame; wild: metade pos,
    // metade neg; both: 1/3 tame, 1/3 pos, 1/3 neg.
    var tame_cnt: i64 = 0;
    var pos_cnt: i64 = 0;
    var neg_cnt: i64 = 0;
    if mode == "tamed" {
        tame_cnt = 256;
    } else if mode == "wild" {
        pos_cnt = 128;
        neg_cnt = 128;
    } else {
        tame_cnt = 86;
        pos_cnt = 85;
        neg_cnt = 85;
    }

    // Multi-thread: cada worker recebe uma copia do trabalho e
    // devolve os DPs por fila; a main escreve os arquivos.
    // O walk precisa do binario compilado (goose build): o
    // goose run nao suporta threads.
    qlimit<DpRec>(100000);
    qlimit<Progress>(1024);
    qlimit<WorkerDone>(64);
    qlimit<StateRec>(256);
    var job = WalkJob {
        jump_pts, jump_dists, treated, gp, tamed_lim, wild_lim,
        tamed_exp, wild_exp, mult2_exp, dp,
        tame_cnt, pos_cnt, neg_cnt, time, seed, 0,
        false, [default<Kang>(); 256], 0, save,
    };
    var ids: i64[64] = [0; 64];
    for th in threads {
        job.thread_id = th;
        if st_ok {
            job.resume = true;
            for i in 256 {
                job.resume_kangs[i] = st.kangs[th * 256 + i];
            }
            job.resume_srng = st.srng[th];
        }
        ids[th] = thread_spawn(walk_worker, job);
    }

    var buf_neg: u8[>..] = [];
    var buf_pos: u8[>..] = [];
    var buf_tamed: u8[>..] = [];
    var ops: i64 = if st_ok { st.ops } else { 0 };
    var cnt_tamed: i64 = if st_ok { st.cnt_tamed } else { 0 };
    var cnt_pos: i64 = if st_ok { st.cnt_pos } else { 0 };
    var cnt_neg: i64 = if st_ok { st.cnt_neg } else { 0 };
    let saved_elapsed_ns: i64 = if st_ok { st.elapsed_ns } else { 0 };
    let start_ns = clock_ns();
    var last_save_ns = start_ns;
    var done_count: i64 = 0;
    // Ultimos StateRecs recebidos, por thread, para o checkpoint.
    var state_recs: StateRec[64] = [default<StateRec>(); 64];
    var state_rounds: i64[64] = [0; 64];
    var state_written_round: i64 = 0;
    while done_count < threads {
        // Drena os DPs que chegaram e guarda nos buffers.
        while true {
            let rec, ok = qpoll<DpRec>();
            if !ok { break; }
            if rec.kind == 0 {
                push_tamed_rec(buf_tamed, rec.pt, rec.dist);
                cnt_tamed++;
            } else if rec.kind == 1 {
                push_wild_rec(buf_pos, rec.pt, rec.dist);
                cnt_pos++;
            } else {
                push_wild_rec(buf_neg, rec.pt, rec.dist);
                cnt_neg++;
            }
        }
        while true {
            let pr, okp = qpoll<Progress>();
            if !okp { break; }
            ops += pr.ops;
        }
        while true {
            let sr, oks = qpoll<StateRec>();
            if !oks { break; }
            state_recs[sr.thread_id] = sr;
            state_rounds[sr.thread_id] = sr.round;
        }
        var min_round = state_rounds[0];
        for th in threads {
            if state_rounds[th] < min_round { min_round = state_rounds[th]; }
        }
        if min_round > state_written_round {
            state_written_round = min_round;
            let nst = make_state(mode, dp, range, mp, half, tamed, wild,
                save, seed, threads, target_pt, treated, gp,
                mult1_exp, mult2_exp, tamed_exp, wild_exp, jump_bit,
                tame_cnt, pos_cnt, neg_cnt, jump_dists, jump_pts,
                state_recs, ops, cnt_tamed, cnt_pos, cnt_neg,
                saved_elapsed_ns + (clock_ns() - start_ns));
            if !write_state(nst) {
                print("erro: nao consegui escrever kangaroo.state");
            }
        }
        let wd, okd = qpoll<WorkerDone>();
        if okd {
            done_count++;
        }
        let now_ns = clock_ns();
        if save > 0 && (now_ns - last_save_ns) >= save * 1000000000 {
            if buf_neg.len > 0 {
                let okf = append_file("wild_neg.bin", buf_neg);
                if !okf { print("erro: nao consegui escrever wild_neg.bin"); }
                buf_neg.clear();
            }
            if buf_pos.len > 0 {
                let okf = append_file("wild_pos.bin", buf_pos);
                if !okf { print("erro: nao consegui escrever wild_pos.bin"); }
                buf_pos.clear();
            }
            if buf_tamed.len > 0 {
                let okf = append_file("tamed.bin", buf_tamed);
                if !okf { print("erro: nao consegui escrever tamed.bin"); }
                buf_tamed.clear();
            }
            last_save_ns = now_ns;
            var ts: u8[>..] = [];
            timestamp_now(ts);
            print(ts, " saved: wild_neg ", cnt_neg, ", wild_pos ", cnt_pos,
                  ", tamed ", cnt_tamed, ", ops ", ops,
                  ", elapsed ", (saved_elapsed_ns + (now_ns - start_ns)) / 1000000000, "s");
        }
        if done_count < threads { sleep_ms(5); }
    }
    for th in threads {
        thread_wait(ids[th]);
    }
    // Drena o que ainda estava na fila e salva o resto.
    while true {
        let rec, ok = qpoll<DpRec>();
        if !ok { break; }
        if rec.kind == 0 {
            push_tamed_rec(buf_tamed, rec.pt, rec.dist);
            cnt_tamed++;
        } else if rec.kind == 1 {
            push_wild_rec(buf_pos, rec.pt, rec.dist);
            cnt_pos++;
        } else {
            push_wild_rec(buf_neg, rec.pt, rec.dist);
            cnt_neg++;
        }
    }
    if buf_neg.len > 0 {
        let okf = append_file("wild_neg.bin", buf_neg);
        if !okf { print("erro: nao consegui escrever wild_neg.bin"); }
        buf_neg.clear();
    }
    if buf_pos.len > 0 {
        let okf = append_file("wild_pos.bin", buf_pos);
        if !okf { print("erro: nao consegui escrever wild_pos.bin"); }
        buf_pos.clear();
    }
    if buf_tamed.len > 0 {
        let okf = append_file("tamed.bin", buf_tamed);
        if !okf { print("erro: nao consegui escrever tamed.bin"); }
        buf_tamed.clear();
    }
    // Checkpoint final com os ultimos estados dos workers.
    while true {
        let sr, oks = qpoll<StateRec>();
        if !oks { break; }
        state_recs[sr.thread_id] = sr;
        state_rounds[sr.thread_id] = sr.round;
    }
    var min_round = state_rounds[0];
    for th in threads {
        if state_rounds[th] < min_round { min_round = state_rounds[th]; }
    }
    if min_round > state_written_round {
        state_written_round = min_round;
        let nst = make_state(mode, dp, range, mp, half, tamed, wild,
            save, seed, threads, target_pt, treated, gp,
            mult1_exp, mult2_exp, tamed_exp, wild_exp, jump_bit,
            tame_cnt, pos_cnt, neg_cnt, jump_dists, jump_pts,
            state_recs, ops, cnt_tamed, cnt_pos, cnt_neg,
            saved_elapsed_ns + (clock_ns() - start_ns));
        if !write_state(nst) {
            print("erro: nao consegui escrever kangaroo.state");
        }
    }
    let end_ns = clock_ns();
    var ts: u8[>..] = [];
    timestamp_now(ts);
    print(ts, " saved: wild_neg ", cnt_neg, ", wild_pos ", cnt_pos,
          ", tamed ", cnt_tamed, ", ops ", ops,
          ", elapsed ", (saved_elapsed_ns + (end_ns - start_ns)) / 1000000000, "s");
    print("fim.");
}
