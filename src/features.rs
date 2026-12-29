//! Algorithmic phonological and morphological feature extraction.
//!
//! Mirrors `training/features.py` bit-for-bit:
//! - Deterministic 64-bit FNV-1a + SplitMix64 hashing (`hash64`, `hash_bucket_sign`).
//! - Lossless `u32` character n-gram LM symbol & key packing (`encode_lm_symbols`).
//! - 80 dense general structural, orthographic, and phonological features.
//! - Multi-scale L2-normalized (`norm = 2.5`) sparse signed-hashed features.

pub const DENSE_NAME_DIM: usize = 80;
pub const LM_ALPHABET_SIZE: u32 = 29;

const FNV_OFFSET: u64 = 0xCBF2_9CE4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01B3;

#[inline]
pub fn fnv1a_64(data: &[u8]) -> u64 {
    let mut h = FNV_OFFSET;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

#[inline]
pub fn splitmix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    x
}

#[inline]
pub fn hash64(data: &[u8]) -> u64 {
    splitmix64(fnv1a_64(data))
}

#[inline]
pub fn hash_bucket_sign(data: &[u8], mask: usize) -> (usize, f64) {
    let h = hash64(data);
    ((h as usize) & mask, if (h >> 63) == 0 { 1.0 } else { -1.0 })
}

/// Encode normalized ASCII name into LM symbol IDs `[0 (BOS), ..., 28 (EOS)]`.
#[inline]
pub fn encode_lm_symbols(s: &str, out: &mut Vec<u8>) {
    out.clear();
    out.push(0);
    for b in s.bytes() {
        if b.is_ascii_lowercase() {
            out.push(b - b'a' + 1);
        } else if matches!(b, b' ' | b'-' | b'\'') {
            out.push(27);
        }
    }
    out.push(28);
}

#[inline]
pub fn pack_lm_ngram_key(syms: &[u8]) -> u32 {
    let m = syms.len() as u32;
    let mut acc = 0u32;
    for &s in syms {
        acc = acc * LM_ALPHABET_SIZE + (s as u32);
    }
    (m << 25) | acc
}

#[inline]
pub fn pack_lm_ctx_key(syms: &[u8]) -> u32 {
    let k = syms.len() as u32;
    let mut acc = 0u32;
    for &s in syms {
        acc = acc * LM_ALPHABET_SIZE + (s as u32);
    }
    (k << 20) | acc
}

#[inline]
fn is_vowel(b: u8) -> bool {
    matches!(b, b'a' | b'e' | b'i' | b'o' | b'u')
}

#[inline]
fn is_sonorant(b: u8) -> bool {
    matches!(b, b'l' | b'r' | b'm' | b'n' | b'y' | b'w')
}

#[inline]
fn is_fricative(b: u8) -> bool {
    matches!(b, b's' | b'z' | b'f' | b'v' | b'h' | b'x')
}

const END_CHARS: &[u8; 20] = b"aeiuynszrlhdtkmgvwxo";

const PINYIN_ONSETS: &[&str] = &[
    "zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "j", "q", "x", "r",
    "z", "c", "s", "y", "w", "",
];

const ASPIRATES: &[&str] = &["bh", "dh", "gh", "jh", "kh", "chh", "ph", "th"];
const SIBILANTS: &[&str] = &["cz", "sz", "rz", "dz", "szcz", "sh", "zh", "ch"];
const OBSTRUENT_CLUSTERS: &[&str] = &["sch", "tz", "ck", "pf", "ff"];
const LIQUID_GEM_CLUSTERS: &[&str] = &["ll", "rr", "qu", "gu", "gn", "gl", "cc", "tt", "zz"];
const PRENASAL_CLUSTERS: &[&str] = &["gb", "kp", "nw", "nk", "mb", "nd", "ng", "kw", "gw"];
const JAP_FORBIDDEN: &[&str] = &[
    "je", "ti", "tu", "si", "hu", "wu", "yi", "ye", "ng", "th", "ph", "wh", "qu",
];

#[inline]
fn is_pinyin_rime(r: &str) -> bool {
    matches!(
        r,
        "a" | "o" | "e" | "i" | "u" | "v" | "ai" | "ei" | "ao" | "ou" | "an" | "en" | "ang"
            | "eng" | "ong" | "ia" | "ie" | "iao" | "iu" | "ian" | "in" | "iang" | "ing" | "iong"
            | "ua" | "uo" | "uai" | "ui" | "uan" | "un" | "uang" | "ue" | "er"
    )
}

#[inline]
fn is_pinyin_syllable(tok: &str) -> bool {
    PINYIN_ONSETS
        .iter()
        .any(|&ons| tok.strip_prefix(ons).is_some_and(is_pinyin_rime))
}

pub fn pinyin_grammar_score(s: &str) -> f64 {
    let mut covered = 0usize;
    let mut total = 0usize;
    let mut any_tok = false;

    for tok in s
        .split(|c: char| c == ' ' || c == '-' || c == '\'')
        .filter(|t| !t.is_empty())
    {
        any_tok = true;
        let n = tok.len();
        total += n;
        if n > 8 {
            continue;
        }
        if is_pinyin_syllable(tok) {
            covered += n;
            continue;
        }
        let mut i = 0usize;
        let mut syls = 0usize;
        let mut tok_cov = 0usize;
        while i < n {
            let mut matched = 0usize;
            for l in (1..=6.min(n - i)).rev() {
                if is_pinyin_syllable(&tok[i..i + l]) {
                    matched = l;
                    break;
                }
            }
            if matched > 0 {
                tok_cov += matched;
                syls += 1;
                i += matched;
            } else {
                i += 1;
            }
        }
        if syls <= 2 || (syls == 3 && n <= 7) {
            covered += tok_cov;
        }
    }
    if !any_tok {
        return 0.0;
    }
    (covered as f64) / (total.max(1) as f64)
}

pub fn japanese_mora_score(s: &str) -> f64 {
    let raw: Vec<u8> = s.bytes().filter(|b| b.is_ascii_lowercase()).collect();
    let n = raw.len();
    if n < 4 || raw.iter().any(|&b| matches!(b, b'l' | b'v' | b'q' | b'x')) {
        return 0.0;
    }
    // SAFETY: `raw` contains only lowercase ASCII letters.
    let raw_str = unsafe { std::str::from_utf8_unchecked(&raw) };
    if JAP_FORBIDDEN.iter().any(|&bad| raw_str.contains(bad)) {
        return 0.0;
    }
    for (idx, &ch) in raw.iter().enumerate() {
        if ch == b'c' && (idx + 1 >= n || raw[idx + 1] != b'h') {
            return 0.0;
        }
        if ch == b'f' && (idx + 1 >= n || raw[idx + 1] != b'u') {
            return 0.0;
        }
    }
    let mut i = 0usize;
    let mut good = 0usize;
    while i < n {
        let c = raw[i];
        if is_vowel(c) {
            good += 1;
            i += 1;
        } else if c == b'n' && (i + 1 == n || !is_vowel(raw[i + 1])) {
            good += 1;
            i += 1;
        } else if i + 2 < n
            && matches!(
                &raw[i..i + 2],
                b"sh"
                    | b"ch"
                    | b"ts"
                    | b"ky"
                    | b"gy"
                    | b"sy"
                    | b"zy"
                    | b"ty"
                    | b"ny"
                    | b"hy"
                    | b"by"
                    | b"py"
                    | b"my"
                    | b"ry"
            )
            && is_vowel(raw[i + 2])
        {
            good += 3;
            i += 3;
        } else if i + 1 < n && is_vowel(raw[i + 1]) {
            good += 2;
            i += 2;
        } else if i + 1 < n && raw[i] == raw[i + 1] && matches!(c, b'k' | b's' | b't' | b'p') {
            good += 1;
            i += 1;
        } else {
            i += 1;
        }
    }
    (good as f64) / (n as f64)
}

pub fn phonetic_form(s: &str) -> String {
    let raw: Vec<u8> = s.bytes().filter(|b| b.is_ascii_lowercase()).collect();
    let n = raw.len();
    if n == 0 {
        return String::new();
    }
    let mut out = Vec::with_capacity(n + 2);
    let mut i = 0usize;
    while i < n {
        let rest = &raw[i..];
        if i == 0 && matches!(rest, [b'k', b'n', ..] | [b'w', b'r', ..] | [b'p', b's', ..]) {
            i += 1;
            continue;
        }
        let (sym, step): (&[u8], usize) = match rest {
            [b't', b'c', b'h', ..] => (b"C", 3),
            [b's', b'c', b'h', ..] => (b"S", 3),
            [b'g', b'h', b't', ..] => (b"t", 3),
            [b'p', b'h', ..] => (b"f", 2),
            [b'c', b'k', ..] => (b"k", 2),
            [b'q', b'u', ..] => (b"kw", 2),
            [b'c', b'h', ..] => (b"C", 2),
            [b's', b'h', ..] => (b"S", 2),
            [b'z', b'h', ..] => (b"Z", 2),
            [b't', b'h', ..] => (b"T", 2),
            [b'n', b'g', ..] => (b"N", 2),
            [b'd', b'g', ..] => (b"j", 2),
            [b'g', b'h', ..] if i > 0 => (b"H", 2),
            [b'c', b'e' | b'i' | b'y', ..] => (b"s", 1),
            [b'c', ..] | [b'q', ..] => (b"k", 1),
            [b'x', ..] => (b"ks", 1),
            [b'y', ..] if i > 0 => (b"i", 1),
            [b'z', ..] => (b"s", 1),
            [b, ..] => (std::slice::from_ref(b), 1),
            [] => unreachable!(),
        };
        out.extend_from_slice(sym);
        i += step;
    }
    out.dedup();
    // SAFETY: only ASCII bytes were pushed.
    unsafe { String::from_utf8_unchecked(out) }
}

pub fn cv_skeleton(s: &str) -> String {
    let out: Vec<u8> = s
        .bytes()
        .map(|b| {
            if is_vowel(b) {
                b'V'
            } else if b == b'y' {
                b'Y'
            } else if matches!(b, b'l' | b'r') {
                b'L'
            } else if matches!(b, b'm' | b'n') {
                b'N'
            } else if matches!(b, b's' | b'z' | b'x') {
                b'S'
            } else if b == b'h' {
                b'H'
            } else if b.is_ascii_lowercase() {
                b'C'
            } else {
                b'_'
            }
        })
        .collect();
    // SAFETY: only ASCII bytes were pushed.
    unsafe { String::from_utf8_unchecked(out) }
}

pub fn consonant_skeleton(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_lowercase() && !is_vowel(b) {
            if out.last().copied() != Some(b) {
                out.push(b);
            }
        }
    }
    out
}

#[inline]
fn count_matches(s: &str, patterns: &[&str]) -> f64 {
    patterns.iter().filter(|&&p| s.contains(p)).count() as f64
}

pub fn extract_dense_name_features(s: &str) -> [f64; DENSE_NAME_DIM] {
    let mut feats = [0.0f64; DENSE_NAME_DIM];
    if s.is_empty() {
        return feats;
    }

    let n = s.len();
    let mut n_let = 0usize;
    let mut first_letter = 0u8;
    let mut second_letter = 0u8;
    let mut penult_letter = 0u8;
    let mut last_letter = 0u8;

    let mut n_vowels = 0usize;
    let mut n_y = 0usize;
    let mut n_rare = 0usize;
    let mut n_sonorants = 0usize;
    let mut n_fricatives = 0usize;
    let mut max_cons = 0usize;
    let mut cur_cons = 0usize;
    let mut max_vow = 0usize;
    let mut cur_vow = 0usize;
    let mut doubles = 0usize;
    let mut syllables = 0usize;
    let mut vv_pairs = 0usize;
    let mut cv_trans = 0usize;
    let mut has_double_cons = 0.0f64;
    let mut prev_vow = false;
    let mut prev_ch = 0u8;
    let mut letter_counts = [0.0f64; 26];

    for b in s.bytes() {
        if !b.is_ascii_lowercase() {
            continue;
        }
        if n_let == 0 {
            first_letter = b;
        } else if n_let == 1 {
            second_letter = b;
        }
        penult_letter = last_letter;
        last_letter = b;
        let is_v = is_vowel(b);
        if n_let > 0 && is_v != prev_vow {
            cv_trans += 1;
        }
        n_let += 1;
        letter_counts[(b - b'a') as usize] += 1.0;

        if is_sonorant(b) {
            n_sonorants += 1;
        }
        if is_fricative(b) {
            n_fricatives += 1;
        }
        if is_v {
            n_vowels += 1;
            cur_vow += 1;
            max_vow = max_vow.max(cur_vow);
            cur_cons = 0;
            if prev_vow {
                vv_pairs += 1;
            } else {
                syllables += 1;
            }
            prev_vow = true;
        } else {
            if b == b'y' {
                n_y += 1;
            }
            if matches!(b, b'q' | b'x' | b'z' | b'j' | b'k' | b'w' | b'v') {
                n_rare += 1;
            }
            cur_cons += 1;
            max_cons = max_cons.max(cur_cons);
            cur_vow = 0;
            prev_vow = false;
        }
        if b == prev_ch {
            doubles += 1;
            if !is_v {
                has_double_cons = 1.0;
            }
        }
        prev_ch = b;
    }

    let inv_let = 1.0 / (n_let.max(1) as f64);
    let num_toks = s
        .split(|c: char| c == ' ' || c == '-')
        .filter(|t| !t.is_empty())
        .count();

    // 14 structural stats (0..14)
    feats[0] = ((n as f64) / 12.0).min(2.0);
    feats[1] = (n as f64).ln_1p() / 3.0;
    feats[2] = if n <= 2 { 1.0 } else { 0.0 };
    feats[3] = if n <= 3 { 1.0 } else { 0.0 };
    feats[4] = if n >= 9 { 1.0 } else { 0.0 };
    feats[5] = (n_vowels as f64) * inv_let;
    feats[6] = (n_y as f64) * inv_let;
    feats[7] = (n_rare as f64) * inv_let;
    feats[8] = ((max_cons as f64) / 4.0).min(2.0);
    feats[9] = ((max_vow as f64) / 3.0).min(2.0);
    feats[10] = ((doubles as f64) / 3.0).min(2.0);
    feats[11] = ((syllables as f64) / 5.0).min(2.0);
    feats[12] = if n_let > 0 && is_vowel(first_letter) { 1.0 } else { 0.0 };
    feats[13] = if n_let > 0 && is_vowel(last_letter) { 1.0 } else { 0.0 };

    // 20 ending-char flags (14..34)
    for (i, &ec) in END_CHARS.iter().enumerate() {
        feats[14 + i] = if n_let > 0 && last_letter == ec { 1.0 } else { 0.0 };
    }

    // 26 letter frequencies (34..60)
    for i in 0..26 {
        feats[34 + i] = letter_counts[i] * inv_let;
    }

    // 5 punctuation/token features (60..65)
    let sb = s.as_bytes();
    feats[60] = if s.contains(' ') { 1.0 } else { 0.0 };
    feats[61] = if s.contains('-') { 1.0 } else { 0.0 };
    feats[62] = if s.contains('\'') { 1.0 } else { 0.0 };
    feats[63] = ((num_toks as f64) / 3.0).min(2.0);
    feats[64] = if n >= 2 && sb[1] == b'\'' { 1.0 } else { 0.0 };

    // 2 pure algorithmic phonotactic scores (65..67)
    feats[65] = pinyin_grammar_score(s);
    feats[66] = japanese_mora_score(s);

    // 13 general phonological class & cluster indicators (67..80)
    let init_prenasal = if n >= 4
        && matches!(sb[0], b'n' | b'm')
        && !is_vowel(sb[1])
        && sb[1] != b'y'
        && sb[1].is_ascii_lowercase()
    {
        1.0
    } else {
        0.0
    };
    feats[67] = if n_let >= 2 {
        (cv_trans as f64) / ((n_let - 1) as f64)
    } else {
        0.0
    };
    feats[68] = (n_sonorants as f64) * inv_let;
    feats[69] = (n_fricatives as f64) * inv_let;
    feats[70] = if n_let >= 2 && !is_vowel(first_letter) && !is_vowel(second_letter) {
        1.0
    } else {
        0.0
    };
    feats[71] = (count_matches(s, ASPIRATES) / 2.0).min(1.5);
    feats[72] = (count_matches(s, SIBILANTS) / 2.0).min(1.5);
    feats[73] = (count_matches(s, OBSTRUENT_CLUSTERS) / 2.0).min(1.5);
    feats[74] = (count_matches(s, LIQUID_GEM_CLUSTERS) / 2.0).min(1.5);
    feats[75] = ((count_matches(s, PRENASAL_CLUSTERS) + init_prenasal) / 2.0).min(1.5);
    feats[76] = if (s.contains('q') && !s.contains("qu")) || (s.contains("qu") && !s.starts_with("qu")) {
        1.0
    } else {
        0.0
    };
    feats[77] = has_double_cons;
    feats[78] = ((vv_pairs as f64) * inv_let * 3.0).min(1.5);
    feats[79] = if n_let >= 2 && is_vowel(penult_letter) { 1.0 } else { 0.0 };

    feats
}

#[inline]
fn len_bucket_byte(n: usize) -> u8 {
    match n {
        0..=3 => b'0',
        4..=5 => b'1',
        6..=7 => b'2',
        8..=10 => b'3',
        _ => b'4',
    }
}

/// Reusable scratch buffers for zero-allocation-per-name sparse feature extraction.
#[derive(Default)]
pub struct SparseScratch {
    key_buf: Vec<u8>,
    padded_buf: Vec<u8>,
    raw_entries: Vec<(usize, f64)>,
}

impl SparseScratch {
    pub fn new() -> Self {
        Self {
            key_buf: Vec::with_capacity(64),
            padded_buf: Vec::with_capacity(64),
            raw_entries: Vec::with_capacity(256),
        }
    }

    #[inline]
    fn add_parts(&mut self, parts: &[&[u8]], mask: usize, weight: f64) {
        self.key_buf.clear();
        for p in parts {
            self.key_buf.extend_from_slice(p);
        }
        let (b, sign) = hash_bucket_sign(&self.key_buf, mask);
        self.raw_entries.push((b, sign * weight));
    }

    fn emit_token_grams(&mut self, tok: &str, ns: &[u8], scale: f64, mask: usize) {
        let tb = tok.as_bytes();
        let tn = tb.len();
        if tn == 0 {
            return;
        }

        let max_pre = if tn >= 5 { 5.min(tn - 1) } else { 5.min(tn) };
        for k in 1..=max_pre {
            self.add_parts(&[ns, b"P:", &tb[..k]], mask, scale * if k >= 2 { 1.2 } else { 0.7 });
        }

        let max_suf = if tn >= 5 { 6.min(tn - 1) } else { 6.min(tn) };
        for k in 1..=max_suf {
            self.add_parts(
                &[ns, b"S:", &tb[tn - k..]],
                mask,
                scale * if k >= 2 { 1.4 } else { 0.9 },
            );
        }

        let lb = [len_bucket_byte(tn)];
        if tn >= 2 {
            self.add_parts(&[ns, b"SL1:", &tb[tn - 1..], b"_", &lb], mask, scale * 0.9);
            self.add_parts(&[ns, b"SL2:", &tb[tn - 2..], b"_", &lb], mask, scale * 1.1);
        }
        if tn >= 3 {
            self.add_parts(&[ns, b"SL3:", &tb[tn - 3..], b"_", &lb], mask, scale * 1.1);
        }

        if tn >= 4 {
            self.add_parts(&[ns, b"PS22:", &tb[..2], b"_", &tb[tn - 2..]], mask, scale * 0.9);
            self.add_parts(&[ns, b"PS13:", &tb[..1], b"_", &tb[tn - 3..]], mask, scale * 0.8);
            self.add_parts(&[ns, b"I1:", &tb[1..3]], mask, scale * 0.65);
            self.add_parts(&[ns, b"E1:", &tb[tn - 4..tn - 1]], mask, scale * 0.75);
        }
        if tn >= 5 {
            self.add_parts(&[ns, b"PS23:", &tb[..2], b"_", &tb[tn - 3..]], mask, scale * 0.9);
        }

        self.padded_buf.clear();
        self.padded_buf.push(b'^');
        self.padded_buf.extend_from_slice(tb);
        self.padded_buf.push(b'$');
        let pn = self.padded_buf.len();
        for ng in 2..=6 {
            if pn < ng {
                continue;
            }
            let w = scale
                * match ng {
                    2 => 0.8,
                    3 | 4 => 1.0,
                    5 => 0.95,
                    _ => 0.85,
                };
            for i in 0..=(pn - ng) {
                if tn >= 4 && i == 0 && ng == pn {
                    continue;
                }
                self.key_buf.clear();
                self.key_buf.extend_from_slice(ns);
                self.key_buf.extend_from_slice(b"N:");
                self.key_buf.extend_from_slice(&self.padded_buf[i..i + ng]);
                let (b, sign) = hash_bucket_sign(&self.key_buf, mask);
                self.raw_entries.push((b, sign * w));
            }
        }

        if tn >= 4 {
            self.add_parts(
                &[ns, b"SK:", &tb[tn - 3..tn - 2], b"_", &tb[tn - 1..]],
                mask,
                scale * 0.7,
            );
            self.add_parts(
                &[ns, b"SK4:", &tb[tn - 4..tn - 3], b"_", &tb[tn - 1..]],
                mask,
                scale * 0.6,
            );
        }
    }

    /// Extract L2-normalized (`norm = 2.5`) sparse hashed `(bucket, value)` pairs into `out`.
    pub fn extract_into(&mut self, s: &str, num_buckets: usize, out: &mut Vec<(usize, f64)>) {
        out.clear();
        if s.is_empty() {
            return;
        }
        let mask = num_buckets - 1;
        self.raw_entries.clear();

        self.emit_token_grams(s, b"", 1.0, mask);

        if s.contains(' ') || s.contains('-') || s.contains('\'') {
            let mut first_part = "";
            let mut last_part = "";
            let mut count = 0usize;
            for part in s
                .split(|c: char| c == ' ' || c == '-' || c == '\'')
                .filter(|t| !t.is_empty())
            {
                if count == 0 {
                    first_part = part;
                }
                last_part = part;
                count += 1;
            }
            if count >= 2 {
                let p0 = first_part.as_bytes();
                let pl = last_part.as_bytes();
                self.add_parts(&[b"T0:", p0], mask, 1.2);
                self.add_parts(&[b"TL:", pl], mask, 1.0);
                self.add_parts(&[b"T0L:", &p0[..p0.len().min(3)], b"_", &pl[..pl.len().min(3)]], mask, 0.75);
                self.emit_token_grams(first_part, b"A", 0.65, mask);
                self.emit_token_grams(last_part, b"Z", 0.85, mask);
            }
        }

        let ph = phonetic_form(s);
        let phb = ph.as_bytes();
        let pn = phb.len();
        if pn >= 2 {
            for k in 2..=5.min(pn) {
                if pn >= 5 && k == pn {
                    continue;
                }
                self.add_parts(&[b"PP:", &phb[..k]], mask, 0.75);
                self.add_parts(&[b"PS:", &phb[pn - k..]], mask, 0.85);
            }
            for ng in [3usize, 4usize] {
                if pn >= ng {
                    for i in 0..=(pn - ng) {
                        if pn >= 5 && i == 0 && ng == pn {
                            continue;
                        }
                        self.add_parts(&[b"PN:", &phb[i..i + ng]], mask, 0.65);
                    }
                }
            }
        }

        let cs = consonant_skeleton(s);
        let csn = cs.len();
        if csn >= 2 {
            if csn <= 7 {
                self.add_parts(&[b"CSF:", &cs], mask, 0.7);
            }
            for k in 2..=4.min(csn) {
                if csn >= 4 && k == csn {
                    continue;
                }
                self.add_parts(&[b"CSP:", &cs[..k]], mask, 0.65);
                self.add_parts(&[b"CSS:", &cs[csn - k..]], mask, 0.7);
            }
            if csn >= 3 {
                for i in 0..=(csn - 3) {
                    self.add_parts(&[b"CSN:", &cs[i..i + 3]], mask, 0.6);
                }
            }
        }

        let cv = cv_skeleton(s);
        let cvb = cv.as_bytes();
        let cn = cvb.len();
        if cn >= 2 {
            if cn <= 9 {
                self.add_parts(&[b"CVF:", cvb], mask, 0.5);
            }
            for k in [3usize, 4usize, 5usize] {
                if cn >= k {
                    self.add_parts(&[b"CVP:", &cvb[..k]], mask, 0.45);
                    self.add_parts(&[b"CVS:", &cvb[cn - k..]], mask, 0.55);
                }
            }
            let mut vowels = [0u8; 8];
            let mut vlen = 0usize;
            for b in s.bytes() {
                if is_vowel(b) {
                    if vlen < vowels.len() {
                        vowels[vlen] = b;
                    }
                    vlen += 1;
                }
            }
            if (1..=6).contains(&vlen) {
                self.add_parts(&[b"VS:", &vowels[..vlen]], mask, 0.45);
            }
        }

        self.raw_entries.sort_unstable_by_key(|&(b, _)| b);
        let mut sq = 0.0f64;
        let mut i = 0usize;
        let m = self.raw_entries.len();
        while i < m {
            let b = self.raw_entries[i].0;
            let mut sum = self.raw_entries[i].1;
            i += 1;
            while i < m && self.raw_entries[i].0 == b {
                sum += self.raw_entries[i].1;
                i += 1;
            }
            sq += sum * sum;
            out.push((b, sum));
        }
        if sq > 0.0 {
            let scale_norm = 2.5 / sq.sqrt();
            for (_, v) in out.iter_mut() {
                *v *= scale_norm;
            }
        }
    }
}
