//! Ultra-fast, zero-allocation-friendly Unicode & personal-name normalization.
//!
//! Designed for scanning millions of Polars `String` rows with reusable scratch buffers:
//! - ASCII fast-path skips Unicode NFKD iteration completely (~95%+ of US names).
//! - Unicode path runs NFKD decomposition plus explicit folding for non-decomposing
//!   Latin characters (`ß -> ss`, `æ -> ae`, `œ -> oe`, `ø -> o`, `ł -> l`, `đ/ð -> d`,
//!   `þ -> th`, `ı -> i`), smart quotes, and Unicode dashes.
//! - Preserves meaningful internal punctuation in names (`o'connor`, `jean-luc`,
//!   `de la cruz`) while stripping stray punctuation, honorific prefixes (`dr`, `mr`,
//!   `mrs`, `ms`, `prof`, ...), and generational/credential suffixes (`jr`, `sr`, `ii`,
//!   `iii`, `iv`, `phd`, `md`, ...).

use unicode_normalization::UnicodeNormalization;

/// Reusable scratch buffers allowing zero heap allocations per row once warmed up.
#[derive(Debug, Default, Clone)]
pub struct NormalizerScratch {
    folded: String,
    cleaned: String,
    tokens: Vec<(usize, usize)>,
    aux: String,
}

impl NormalizerScratch {
    #[inline]
    pub fn new() -> Self {
        Self {
            folded: String::with_capacity(64),
            cleaned: String::with_capacity(64),
            tokens: Vec::with_capacity(8),
            aux: String::with_capacity(64),
        }
    }

    /// Normalize `input` into `out`, clearing `out` first and reusing its capacity.
    pub fn normalize_into(&mut self, input: &str, out: &mut String) {
        out.clear();
        if input.is_empty() {
            return;
        }

        // Step 1: Fold Unicode/ASCII to lowercase ASCII + separator spaces,
        // keeping `.`, `'`, `-` temporarily for smart token cleanup.
        self.folded.clear();
        if input.is_ascii() {
            fold_ascii(input.as_bytes(), &mut self.folded);
        } else {
            fold_unicode(input, &mut self.folded);
        }

        if self.folded.is_empty() {
            return;
        }

        // Step 2: Tokenize on ASCII spaces, clean dots / stray hyphens / apostrophes,
        // and split glued prefix-dot forms like "dr.john" -> ["dr", "john"].
        self.cleaned.clear();
        self.tokens.clear();

        for raw_tok in self.folded.split_ascii_whitespace() {
            // Check for glued prefix + dot + name (e.g. "dr.john", "mr.smith").
            if let Some(dot_pos) = raw_tok.find('.') {
                let left = &raw_tok[..dot_pos];
                let right = &raw_tok[dot_pos + 1..];
                if !left.is_empty()
                    && right.len() >= 2
                    && !right.contains('.')
                    && is_prefix(left)
                {
                    push_cleaned_token(left, &mut self.cleaned, &mut self.tokens);
                    push_cleaned_token(right, &mut self.cleaned, &mut self.tokens);
                    continue;
                }
            }
            push_cleaned_token(raw_tok, &mut self.cleaned, &mut self.tokens);
        }

        if self.tokens.is_empty() {
            return;
        }

        // Step 3: Strip leading honorific prefixes and trailing suffixes.
        let mut start = 0usize;
        let mut end = self.tokens.len();

        while start < end {
            let (s, e) = self.tokens[start];
            if is_prefix(&self.cleaned[s..e]) {
                start += 1;
            } else {
                break;
            }
        }

        while end > start {
            let (s, e) = self.tokens[end - 1];
            if is_suffix(&self.cleaned[s..e]) {
                end -= 1;
            } else {
                break;
            }
        }

        // Step 4: Join remaining tokens with single ASCII spaces.
        for (i, &(s, e)) in self.tokens[start..end].iter().enumerate() {
            if i > 0 {
                out.push(' ');
            }
            out.push_str(&self.cleaned[s..e]);
        }
    }

    /// Convenience helper normalizing an optional `(first, last)` pair into reusable outputs.
    #[inline]
    pub fn normalize_pair_into(
        &mut self,
        first: Option<&str>,
        last: Option<&str>,
        first_out: &mut String,
        last_out: &mut String,
    ) {
        match first {
            Some(f) => self.normalize_into(f, first_out),
            None => first_out.clear(),
        }
        match last {
            Some(l) => self.normalize_into(l, last_out),
            None => last_out.clear(),
        }
    }
}

/// Standalone convenience wrapper for normalizing a single name string.
#[inline]
pub fn normalize_name(input: &str) -> String {
    let mut scratch = NormalizerScratch::new();
    let mut out = String::with_capacity(input.len());
    scratch.normalize_into(input, &mut out);
    out
}

/// Split a messy full name into normalized `(first, last)` components, reusing scratch buffers.
///
/// Handles:
/// - `"Last, First [Middle]"` format (e.g. `"Smith, John A."` -> `("john", "smith")`)
/// - Trailing suffix commas (e.g. `"John Smith, Jr., Ph.D."` -> `("john", "smith")`, NOT swapped!)
/// - Leading/trailing honorifics and credentials (e.g. `"Dr. María Elena De La Cruz Jr."` -> `("maria", "de la cruz")`)
/// - Leading initial + middle-used-as-first (e.g. `"J. Robert Oppenheimer"` -> `("robert", "oppenheimer")`)
/// - Compound surname particles (`de`, `del`, `la`, `las`, `los`, `da`, `das`, `do`, `dos`,
///   `di`, `du`, `van`, `von`, `ter`, `ten`, `st`, `san`, `santa`, `le`, `al`, `el`, `ben`, `ibn`, `abu`)
/// - Single-token names (e.g. `"Madonna"` -> `("madonna", "")`)
pub fn split_full_name_into(
    scratch: &mut NormalizerScratch,
    input: &str,
    first_out: &mut String,
    last_out: &mut String,
) {
    first_out.clear();
    last_out.clear();
    if input.trim().is_empty() {
        return;
    }

    // Detect comma-separated `"Last, First [Middle] [, Suffix]"` vs `"First Last, Suffix"`.
    if let Some(comma_idx) = input.find(',') {
        let left_raw = &input[..comma_idx];
        let right_raw = &input[comma_idx + 1..];

        // Reuse `scratch.aux` by swapping it out temporarily so we avoid heap allocations.
        let mut aux = std::mem::take(&mut scratch.aux);
        scratch.normalize_into(right_raw, &mut aux);

        if !aux.is_empty() {
            // Genuine "Last, First [Middle]" pattern.
            scratch.normalize_into(left_raw, last_out);
            extract_first_given(&aux, first_out);
            scratch.aux = aux;
            return;
        }
        // Right side was purely suffixes (e.g. "John Smith, Jr."); parse left side normally.
        scratch.normalize_into(left_raw, &mut aux);
        split_normalized_tokens(&aux, first_out, last_out);
        scratch.aux = aux;
        return;
    }

    let mut aux = std::mem::take(&mut scratch.aux);
    scratch.normalize_into(input, &mut aux);
    split_normalized_tokens(&aux, first_out, last_out);
    scratch.aux = aux;
}

/// Standalone convenience wrapper splitting a full name into normalized `(first, last)`.
#[inline]
pub fn split_full_name(input: &str) -> (String, String) {
    let mut scratch = NormalizerScratch::new();
    let mut first = String::with_capacity(input.len());
    let mut last = String::with_capacity(input.len());
    split_full_name_into(&mut scratch, input, &mut first, &mut last);
    (first, last)
}

/// Given normalized given-name tokens (e.g. `"john a"` or `"j robert"` or `"maria elena"`),
/// extract the primary first name into `first_out`.
fn extract_first_given(given_norm: &str, first_out: &mut String) {
    first_out.clear();
    let mut it = given_norm.split_ascii_whitespace();
    let Some(t0) = it.next() else {
        return;
    };
    if t0.len() == 1 {
        // Leading single-letter initial like "J. Robert" -> prefer "robert" if present and >1 char.
        if let Some(t1) = it.next() {
            if t1.len() > 1 {
                first_out.push_str(t1);
                return;
            }
        }
    }
    first_out.push_str(t0);
}

/// Split a whitespace-normalized full name (`"first [middle...] [particles...] last"`)
/// into `(first, last)`.
fn split_normalized_tokens(full_norm: &str, first_out: &mut String, last_out: &mut String) {
    first_out.clear();
    last_out.clear();
    if full_norm.is_empty() {
        return;
    }

    // Stack-allocated slice array for up to 16 tokens (zero heap allocation for normal names).
    let mut stack_toks = [""; 16];
    let mut count = 0usize;
    for tok in full_norm.split_ascii_whitespace() {
        if count < stack_toks.len() {
            stack_toks[count] = tok;
            count += 1;
        } else {
            // Exceedingly rare 16+ token string: keep last token updated.
            stack_toks[15] = tok;
        }
    }
    let toks = &stack_toks[..count];
    match toks.len() {
        0 => {}
        1 => {
            first_out.push_str(toks[0]);
        }
        2 => {
            first_out.push_str(toks[0]);
            last_out.push_str(toks[1]);
        }
        n => {
            // Walk backwards from the surname to include compound surname particles
            // (e.g. "de la cruz", "van der berg", "st clair", "da silva").
            let mut last_start = n - 1;
            while last_start > 1 && is_surname_particle(toks[last_start - 1]) {
                last_start -= 1;
            }

            // Pick first name from toks[..last_start]:
            // Handle leading single-letter initial like "J. Robert Oppenheimer" -> first = "robert".
            if toks[0].len() == 1 && last_start >= 2 && toks[1].len() > 1 {
                first_out.push_str(toks[1]);
            } else {
                first_out.push_str(toks[0]);
            }

            for (i, tok) in toks[last_start..].iter().enumerate() {
                if i > 0 {
                    last_out.push(' ');
                }
                last_out.push_str(tok);
            }
        }
    }
}

/// Multi-word surname prefix particles preserved as part of compound surnames.
#[inline]
fn is_surname_particle(tok: &str) -> bool {
    matches!(
        tok,
        "de" | "del"
            | "della"
            | "di"
            | "da"
            | "das"
            | "do"
            | "dos"
            | "du"
            | "la"
            | "las"
            | "le"
            | "les"
            | "lo"
            | "los"
            | "van"
            | "von"
            | "der"
            | "den"
            | "ter"
            | "ten"
            | "st"
            | "saint"
            | "san"
            | "santa"
            | "al"
            | "el"
            | "ben"
            | "ibn"
            | "abu"
            | "bin"
            | "mac"
            | "mc"
    )
}

/// Fast-path ASCII folding: lowercases letters, keeps `.`, `'`, `-`, turns all other
/// punctuation/digits/whitespace into ASCII space separators.
#[inline]
fn fold_ascii(bytes: &[u8], out: &mut String) {
    let mut prev_space = true;
    for &b in bytes {
        match b {
            b'a'..=b'z' => {
                out.push(b as char);
                prev_space = false;
            }
            b'A'..=b'Z' => {
                out.push((b + 32) as char);
                prev_space = false;
            }
            b'\'' | b'-' | b'.' => {
                out.push(b as char);
                prev_space = false;
            }
            b'`' => {
                out.push('\'');
                prev_space = false;
            }
            _ => {
                if !prev_space {
                    out.push(' ');
                    prev_space = true;
                }
            }
        }
    }
}

/// Unicode NFKD folding with explicit Latin ligature/extended-letter mapping.
fn fold_unicode(input: &str, out: &mut String) {
    let mut prev_space = true;

    for ch in input.chars() {
        // Fast handle ASCII chars inside mixed Unicode strings.
        if ch.is_ascii() {
            let b = ch as u8;
            match b {
                b'a'..=b'z' => {
                    out.push(ch);
                    prev_space = false;
                }
                b'A'..=b'Z' => {
                    out.push((b + 32) as char);
                    prev_space = false;
                }
                b'\'' | b'-' | b'.' => {
                    out.push(ch);
                    prev_space = false;
                }
                b'`' => {
                    out.push('\'');
                    prev_space = false;
                }
                _ => {
                    if !prev_space {
                        out.push(' ');
                        prev_space = true;
                    }
                }
            }
            continue;
        }

        // Special Latin characters that NFKD does NOT decompose into base ASCII letters.
        match ch {
            'ß' | 'ẞ' => {
                out.push_str("ss");
                prev_space = false;
                continue;
            }
            'æ' | 'Æ' => {
                out.push_str("ae");
                prev_space = false;
                continue;
            }
            'œ' | 'Œ' => {
                out.push_str("oe");
                prev_space = false;
                continue;
            }
            'ø' | 'Ø' => {
                out.push('o');
                prev_space = false;
                continue;
            }
            'ł' | 'Ł' => {
                out.push('l');
                prev_space = false;
                continue;
            }
            'đ' | 'Đ' | 'ð' | 'Ð' => {
                out.push('d');
                prev_space = false;
                continue;
            }
            'þ' | 'Þ' => {
                out.push_str("th");
                prev_space = false;
                continue;
            }
            'ı' | 'İ' => {
                out.push('i');
                prev_space = false;
                continue;
            }
            // Curly apostrophes and modifier letter apostrophes -> ASCII apostrophe
            '\u{2018}' | '\u{2019}' | '\u{201B}' | '\u{02BC}' | '\u{00B4}' | '\u{FF07}' => {
                out.push('\'');
                prev_space = false;
                continue;
            }
            // Unicode dashes/hyphens -> ASCII hyphen
            '\u{2010}' | '\u{2011}' | '\u{2012}' | '\u{2013}' | '\u{2014}' | '\u{2015}'
            | '\u{2212}' | '\u{FF0D}' => {
                out.push('-');
                prev_space = false;
                continue;
            }
            // Unicode whitespace -> space separator
            c if c.is_whitespace() => {
                if !prev_space {
                    out.push(' ');
                    prev_space = true;
                }
                continue;
            }
            _ => {}
        }

        // General NFKD decomposition: keep resulting ASCII lowercase letters, drop combining marks.
        let mut emitted_letter = false;
        for d in ch.nfkd() {
            if d.is_ascii_alphabetic() {
                out.push(d.to_ascii_lowercase());
                emitted_letter = true;
                prev_space = false;
            }
        }
        // Treat non-combining, non-letter Unicode punctuation as separators.
        if !emitted_letter && !is_combining_mark(ch) && !prev_space {
            out.push(' ');
            prev_space = true;
        }
    }
}

#[inline]
fn is_combining_mark(c: char) -> bool {
    matches!(
        c as u32,
        0x0300..=0x036F | 0x1AB0..=0x1AFF | 0x1DC0..=0x1DFF | 0x20D0..=0x20FF | 0xFE20..=0xFE2F
    )
}

/// Clean a single raw token: strip dots, collapse consecutive hyphens/apostrophes,
/// trim leading/trailing hyphens/apostrophes, and require at least one ASCII letter.
fn push_cleaned_token(raw: &str, cleaned: &mut String, tokens: &mut Vec<(usize, usize)>) {
    let start = cleaned.len();
    let mut prev_punct: Option<u8> = None;
    let mut has_alpha = false;

    for b in raw.bytes() {
        match b {
            b'a'..=b'z' => {
                cleaned.push(b as char);
                prev_punct = None;
                has_alpha = true;
            }
            b'\'' | b'-' => {
                // Only keep internal apostrophes/hyphens (skip leading or consecutive duplicates).
                if has_alpha && prev_punct != Some(b) {
                    cleaned.push(b as char);
                    prev_punct = Some(b);
                }
            }
            b'.' => {
                // Dots inside abbreviations like "ph.d.", "m.d.", "jr.", "st." are stripped.
            }
            _ => {}
        }
    }

    // Trim trailing hyphens or apostrophes.
    while cleaned.len() > start {
        let last = cleaned.as_bytes()[cleaned.len() - 1];
        if last == b'-' || last == b'\'' {
            cleaned.pop();
        } else {
            break;
        }
    }

    let end = cleaned.len();
    if has_alpha && end > start {
        tokens.push((start, end));
    } else {
        cleaned.truncate(start);
    }
}

/// Honorific / title prefixes stripped from the start of a name.
#[inline]
fn is_prefix(tok: &str) -> bool {
    matches!(
        tok,
        "mr" | "mrs"
            | "ms"
            | "miss"
            | "mx"
            | "dr"
            | "prof"
            | "professor"
            | "rev"
            | "reverend"
            | "sir"
            | "hon"
            | "honorable"
            | "capt"
            | "captain"
            | "col"
            | "colonel"
            | "sgt"
            | "sergeant"
            | "lt"
            | "lieutenant"
    )
}

/// Generational and credential suffixes stripped from the end of a name.
/// Carefully excludes common real surnames/initials (e.g., "do", "ma", "ba", "pe", "v", "jd").
#[inline]
fn is_suffix(tok: &str) -> bool {
    matches!(
        tok,
        "jr" | "sr"
            | "ii"
            | "iii"
            | "iv"
            | "phd"
            | "md"
            | "esq"
            | "esquire"
            | "dds"
            | "dvm"
            | "mba"
            | "cpa"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_unicode_diacritics_and_special_latin() {
        assert_eq!(normalize_name("José"), "jose");
        assert_eq!(normalize_name("Nuñez"), "nunez");
        assert_eq!(normalize_name("François"), "francois");
        assert_eq!(normalize_name("Müller"), "muller");
        assert_eq!(normalize_name("Zoë"), "zoe");
        assert_eq!(normalize_name("Łukasz"), "lukasz");
        assert_eq!(normalize_name("Øystein"), "oystein");
        assert_eq!(normalize_name("Weiß"), "weiss");
        assert_eq!(normalize_name("Æthelred"), "aethelred");
        assert_eq!(normalize_name("Cœur"), "coeur");
        assert_eq!(normalize_name("Đorđe"), "dorde");
        assert_eq!(normalize_name("İstanbul"), "istanbul");
    }

    #[test]
    fn test_apostrophes_hyphens_and_compound_surnames() {
        assert_eq!(normalize_name("O'Connor"), "o'connor");
        assert_eq!(normalize_name("O\u{2019}Connor"), "o'connor");
        assert_eq!(normalize_name("D'Angelo"), "d'angelo");
        assert_eq!(normalize_name("Jean-Luc"), "jean-luc");
        assert_eq!(normalize_name("García\u{2013}López"), "garcia-lopez");
        assert_eq!(normalize_name("De La Cruz"), "de la cruz");
        assert_eq!(normalize_name("  van   der   Berg  "), "van der berg");
        assert_eq!(normalize_name("St. Clair"), "st clair");
        assert_eq!(normalize_name("--Smith--"), "smith");
        assert_eq!(normalize_name("Jean--Luc"), "jean-luc");
    }

    #[test]
    fn test_prefixes_and_suffixes() {
        assert_eq!(normalize_name("Dr. José Nuñez"), "jose nunez");
        assert_eq!(normalize_name("Dr.John"), "john");
        assert_eq!(normalize_name("Mr. Robert Downey Jr."), "robert downey");
        assert_eq!(normalize_name("Mrs. Jane Smith, Ph.D."), "jane smith");
        assert_eq!(normalize_name("Ms. Emily Chen, M.D."), "emily chen");
        assert_eq!(normalize_name("Prof. Dr. María De La Cruz III"), "maria de la cruz");
        assert_eq!(normalize_name("John Smith, Jr., M.D."), "john smith");
        assert_eq!(normalize_name("William Gates IV"), "william gates");
        assert_eq!(normalize_name("Henry Ford II"), "henry ford");
        assert_eq!(normalize_name("Martin Luther King Sr."), "martin luther king");
    }

    #[test]
    fn test_real_surnames_not_falsely_stripped() {
        assert_eq!(normalize_name("Do"), "do");
        assert_eq!(normalize_name("Ma"), "ma");
        assert_eq!(normalize_name("Li"), "li");
        assert_eq!(normalize_name("Nguyen"), "nguyen");
        assert_eq!(normalize_name("JD"), "jd");
        assert_eq!(normalize_name("J.R. Smith"), "jr smith");
    }

    #[test]
    fn test_empty_garbage_and_non_latin() {
        assert_eq!(normalize_name(""), "");
        assert_eq!(normalize_name("   \t\n  "), "");
        assert_eq!(normalize_name("---"), "");
        assert_eq!(normalize_name("12345"), "");
        assert_eq!(normalize_name("Dr."), "");
        assert_eq!(normalize_name("Ph.D."), "");
        assert_eq!(normalize_name("Mr. Jr."), "");
        assert_eq!(normalize_name("张伟"), "");
    }

    #[test]
    fn test_scratch_reuse_consistency() {
        let mut scratch = NormalizerScratch::new();
        let mut out = String::new();
        let cases = [
            ("Dr. José Nuñez Ph.D.", "jose nunez"),
            ("O'Connor", "o'connor"),
            ("   ", ""),
            ("De La Cruz, III", "de la cruz"),
            ("MR. JOHN DOE JR", "john doe"),
        ];
        for (inp, expected) in cases {
            scratch.normalize_into(inp, &mut out);
            assert_eq!(out, expected);
        }
    }

    #[test]
    fn test_split_full_name_patterns() {
        assert_eq!(
            split_full_name("Ada Lovelace"),
            ("ada".to_string(), "lovelace".to_string())
        );
        assert_eq!(
            split_full_name("Smith, John A."),
            ("john".to_string(), "smith".to_string())
        );
        assert_eq!(
            split_full_name("Smith, John A., Jr."),
            ("john".to_string(), "smith".to_string())
        );
        assert_eq!(
            split_full_name("John Smith, Jr., Ph.D."),
            ("john".to_string(), "smith".to_string())
        );
        assert_eq!(
            split_full_name("Dr. María Elena De La Cruz Jr."),
            ("maria".to_string(), "de la cruz".to_string())
        );
        assert_eq!(
            split_full_name("J. Robert Oppenheimer"),
            ("robert".to_string(), "oppenheimer".to_string())
        );
        assert_eq!(
            split_full_name("Oppenheimer, J. Robert"),
            ("robert".to_string(), "oppenheimer".to_string())
        );
        assert_eq!(
            split_full_name("Ludwig van Beethoven"),
            ("ludwig".to_string(), "van beethoven".to_string())
        );
        assert_eq!(
            split_full_name("Madonna"),
            ("madonna".to_string(), "".to_string())
        );
        assert_eq!(
            split_full_name("   "),
            ("".to_string(), "".to_string())
        );
    }
}
