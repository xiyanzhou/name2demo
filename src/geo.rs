//! Embedded 2020 US Census DHC Table P11 (Voting-Age 18+) geographic priors.
//!
//! Runs offline with no API key, network calls, or heap allocations on lookup:
//! - Embeds `assets/geo_census2020.bin` (`N2DGEO01`, ~576 KB) directly via `include_bytes!`.
//! - Covers 52 States/DC/PR (`040`), 3,221 Counties (`050`), and 33,615 inhabited 5-digit ZCTAs (`860`).
//! - Uses O(1) direct-indexed tables for States (`[u16; 73]`) and ZCTAs (`[u16; 100_000]`),
//!   plus L1/L2-resident binary search for Counties.
//! - Supports hierarchical fallback `zip -> county -> state` and messy real-world inputs
//!   (unpadded integers, ZIP+4, float strings like `"2138.0"`, 3-digit intra-state county FIPS
//!   combined with state like `wru`, full state names, and 2-letter USPS postal codes).

use std::sync::OnceLock;

/// Embedded `N2DGEO01` binary compiled from US Census 2020 DHC Table P11.
static EMBEDDED_GEO_BIN: &[u8] = include_bytes!("../assets/geo_census2020.bin");

static GLOBAL_GEO: OnceLock<GeoTable> = OnceLock::new();

const MAGIC: &[u8; 8] = b"N2DGEO01";
const FORMAT_VERSION: u32 = 1;
const HEADER_BYTES: usize = 32;
const RECORD_BYTES: usize = 16;
const SCALE_U16: u16 = 65_535;
const INV_SCALE_U16: f64 = 1.0 / 65_535.0;
const SENTINEL_U16: u16 = u16::MAX;

/// Canonical `name2demo-v1` all-ages training prior:
/// `[white, black, hispanic, api, other]`.
pub const PI_MODEL: [f64; 5] = [0.5784, 0.1205, 0.1873, 0.0613, 0.0525];

/// Canonical 2020 US Census 18+ (50 States + DC, SUMLEV 010) marginal prior:
/// `[white, black, hispanic, api, other]`.
pub const PI_US_18PLUS: [f64; 5] = [
    157_118_573.0 / 258_343_281.0,
    30_266_080.0 / 258_343_281.0,
    43_322_792.0 / 258_343_281.0,
    16_165_296.0 / 258_343_281.0,
    11_470_540.0 / 258_343_281.0,
];

/// Default empirical-Bayes Dirichlet shrinkage strength toward `PI_US_18PLUS`.
/// Protects small/zero-cell ZCTAs from hard zeroing or `0/0` NaNs while shifting
/// populous ZCTAs/counties by less than 1e-4.
pub const DEFAULT_SMOOTHING_ALPHA: f64 = 0.5;

/// Granularity level at which a geography lookup matched.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GeoLevel {
    Zip,
    County,
    State,
    None,
}

impl GeoLevel {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Zip => "zip",
            Self::County => "county",
            Self::State => "state",
            Self::None => "none",
        }
    }
}

/// Compact in-memory representation of one Census 2020 DHC P11 record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GeoRecord {
    pub key: u32,
    pub pop18: u32,
    /// Quantized counts out of `65535`: `[white, black, hispanic, api, other]`.
    pub q: [u16; 5],
}

impl GeoRecord {
    /// Decoded raw 2020 Census proportions `[white, black, hispanic, api, other]` summing to ~1.0.
    #[inline]
    pub fn raw_probs_f64(&self) -> [f64; 5] {
        [
            self.q[0] as f64 * INV_SCALE_U16,
            self.q[1] as f64 * INV_SCALE_U16,
            self.q[2] as f64 * INV_SCALE_U16,
            self.q[3] as f64 * INV_SCALE_U16,
            self.q[4] as f64 * INV_SCALE_U16,
        ]
    }

    #[inline]
    pub fn raw_probs_f32(&self) -> [f32; 5] {
        let p = self.raw_probs_f64();
        [
            p[0] as f32,
            p[1] as f32,
            p[2] as f32,
            p[3] as f32,
            p[4] as f32,
        ]
    }

    /// Empirical-Bayes Dirichlet-smoothed probabilities `(pop * p_raw + alpha * pi_us18) / (pop + alpha)`.
    #[inline]
    pub fn smoothed_probs(&self, alpha: f64) -> [f64; 5] {
        if alpha.is_nan() || alpha <= 0.0 {
            return self.raw_probs_f64();
        }
        if alpha.is_infinite() {
            return PI_US_18PLUS;
        }
        let pop = self.pop18 as f64;
        let denom = pop + alpha;
        let scale = pop * INV_SCALE_U16;
        [
            (scale * (self.q[0] as f64) + alpha * PI_US_18PLUS[0]) / denom,
            (scale * (self.q[1] as f64) + alpha * PI_US_18PLUS[1]) / denom,
            (scale * (self.q[2] as f64) + alpha * PI_US_18PLUS[2]) / denom,
            (scale * (self.q[3] as f64) + alpha * PI_US_18PLUS[3]) / denom,
            (scale * (self.q[4] as f64) + alpha * PI_US_18PLUS[4]) / denom,
        ]
    }
}

/// Result of resolving `(zip, county, state)` against the embedded Census 2020 table.
#[derive(Debug, Clone, Copy)]
pub struct GeoMatch {
    pub level: GeoLevel,
    pub record: &'static GeoRecord,
}

impl GeoMatch {
    /// Canonical zero-padded Census code (`"02138"` for ZCTA, `"06037"` for county, `"06"` for state).
    pub fn formatted_code(&self) -> String {
        match self.level {
            GeoLevel::Zip | GeoLevel::County => format!("{:05}", self.record.key),
            GeoLevel::State => format!("{:02}", self.record.key),
            GeoLevel::None => String::new(),
        }
    }
}

/// Embedded 2020 US Census DHC Table P11 lookup structure.
pub struct GeoTable {
    states: Vec<GeoRecord>,
    counties: Vec<GeoRecord>,
    zctas: Vec<GeoRecord>,
    state_index: [u16; 73],
    zcta_index: Vec<u16>,
}

impl GeoTable {
    /// Parse `N2DGEO01` binary bytes into memory and build O(1) lookup indices.
    pub fn from_bytes(raw: &[u8]) -> Result<Self, String> {
        if raw.len() < HEADER_BYTES {
            return Err(format!("geo binary too short: {} bytes", raw.len()));
        }
        if &raw[0..8] != MAGIC {
            return Err("invalid geo binary magic header".to_string());
        }
        let version = u32::from_le_bytes(raw[8..12].try_into().unwrap());
        if version != FORMAT_VERSION {
            return Err(format!("unsupported geo binary version: {version}"));
        }
        let n_states = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
        let n_counties = u32::from_le_bytes(raw[16..20].try_into().unwrap()) as usize;
        let n_zctas = u32::from_le_bytes(raw[20..24].try_into().unwrap()) as usize;

        let total_records = n_states
            .checked_add(n_counties)
            .and_then(|v| v.checked_add(n_zctas))
            .ok_or_else(|| "geo binary record count overflow".to_string())?;
        let expected_len = total_records
            .checked_mul(RECORD_BYTES)
            .and_then(|v| v.checked_add(HEADER_BYTES))
            .ok_or_else(|| "geo binary byte size overflow".to_string())?;
        if raw.len() != expected_len {
            return Err(format!(
                "geo binary size mismatch: got {}, expected {}",
                raw.len(),
                expected_len
            ));
        }

        let mut offset = HEADER_BYTES;
        let mut read_section = |count: usize| -> Result<Vec<GeoRecord>, String> {
            let mut out = Vec::with_capacity(count);
            let mut prev_key = 0u32;
            for idx in 0..count {
                let s = &raw[offset..offset + RECORD_BYTES];
                offset += RECORD_BYTES;
                let key = u32::from_le_bytes(s[0..4].try_into().unwrap());
                let pop18 = u32::from_le_bytes(s[4..8].try_into().unwrap());
                let q0 = u16::from_le_bytes(s[8..10].try_into().unwrap());
                let q1 = u16::from_le_bytes(s[10..12].try_into().unwrap());
                let q2 = u16::from_le_bytes(s[12..14].try_into().unwrap());
                let q3 = u16::from_le_bytes(s[14..16].try_into().unwrap());
                let sum4 = (q0 as u32) + (q1 as u32) + (q2 as u32) + (q3 as u32);
                if sum4 > SCALE_U16 as u32 {
                    return Err(format!("quantized prob sum overflow for key {key}: {sum4}"));
                }
                if idx > 0 && key <= prev_key {
                    return Err(format!("non-ascending key {key} <= {prev_key}"));
                }
                prev_key = key;
                let q4 = SCALE_U16 - (sum4 as u16);
                out.push(GeoRecord {
                    key,
                    pop18,
                    q: [q0, q1, q2, q3, q4],
                });
            }
            Ok(out)
        };

        let states = read_section(n_states)?;
        let counties = read_section(n_counties)?;
        let zctas = read_section(n_zctas)?;

        let mut state_index = [SENTINEL_U16; 73];
        for (i, rec) in states.iter().enumerate() {
            if (rec.key as usize) < state_index.len() {
                state_index[rec.key as usize] = i as u16;
            }
        }

        let mut zcta_index = vec![SENTINEL_U16; 100_000];
        if zctas.len() >= SENTINEL_U16 as usize {
            return Err("zcta count exceeds u16 index capacity".to_string());
        }
        for (i, rec) in zctas.iter().enumerate() {
            if (rec.key as usize) < zcta_index.len() {
                zcta_index[rec.key as usize] = i as u16;
            }
        }

        Ok(Self {
            states,
            counties,
            zctas,
            state_index,
            zcta_index,
        })
    }

    #[inline]
    pub fn state_count(&self) -> usize {
        self.states.len()
    }

    #[inline]
    pub fn county_count(&self) -> usize {
        self.counties.len()
    }

    #[inline]
    pub fn zcta_count(&self) -> usize {
        self.zctas.len()
    }

    #[inline]
    pub fn get_state(&self, fips: u32) -> Option<&GeoRecord> {
        let idx = *self.state_index.get(fips as usize)?;
        (idx != SENTINEL_U16).then(|| &self.states[idx as usize])
    }

    #[inline]
    pub fn get_county(&self, fips: u32) -> Option<&GeoRecord> {
        self.counties
            .binary_search_by_key(&fips, |r| r.key)
            .ok()
            .map(|idx| &self.counties[idx])
    }

    #[inline]
    pub fn get_zcta(&self, zcta: u32) -> Option<&GeoRecord> {
        let idx = *self.zcta_index.get(zcta as usize)?;
        (idx != SENTINEL_U16).then(|| &self.zctas[idx as usize])
    }

    /// Hierarchical lookup: `zip` -> `county` -> `state`.
    /// Also supports 3-digit intra-state county FIPS (e.g., `"063"` + `state="NC"` -> `37063`).
    #[inline]
    pub fn lookup(
        &'static self,
        zip: Option<&str>,
        county: Option<&str>,
        state: Option<&str>,
    ) -> Option<GeoMatch> {
        if let Some(raw_zip) = zip {
            if let Some(zkey) = parse_zip(raw_zip) {
                if let Some(rec) = self.get_zcta(zkey) {
                    return Some(GeoMatch {
                        level: GeoLevel::Zip,
                        record: rec,
                    });
                }
            }
        }

        let state_fips = state.and_then(|s| self.parse_state(s));

        if let Some(raw_county) = county {
            if let Some(ckey) = parse_county(raw_county, state_fips) {
                if let Some(rec) = self.get_county(ckey) {
                    return Some(GeoMatch {
                        level: GeoLevel::County,
                        record: rec,
                    });
                }
            }
        }

        if let Some(sfips) = state_fips {
            if let Some(rec) = self.get_state(sfips) {
                return Some(GeoMatch {
                    level: GeoLevel::State,
                    record: rec,
                });
            }
        }

        None
    }

    /// Parse state code (2-letter USPS postal abbr, 1-2 digit FIPS, Census GEOID, or full name)
    /// and verify it exists in the embedded 52-state table.
    #[inline]
    pub fn parse_state(&self, raw: &str) -> Option<u32> {
        let fips = parse_state_fips(raw)?;
        self.get_state(fips).map(|r| r.key)
    }
}

/// Global singleton `GeoTable` parsed once from embedded `assets/geo_census2020.bin`.
#[inline]
pub fn global_geo() -> &'static GeoTable {
    GLOBAL_GEO.get_or_init(|| {
        GeoTable::from_bytes(EMBEDDED_GEO_BIN)
            .expect("embedded assets/geo_census2020.bin must be valid N2DGEO01")
    })
}

#[inline]
fn trim_quotes_and_ws(s: &str) -> &str {
    s.trim().trim_matches(|c| c == '"' || c == '\'').trim()
}

/// Strip trailing `.0`, `.00`, etc. on float-stringified integer codes (e.g. `"2138.0"` -> `"2138"`).
#[inline]
fn strip_float_zero_suffix(s: &str) -> &str {
    if let Some(dot) = s.find('.') {
        let left = &s[..dot];
        let right = &s[dot + 1..];
        if !left.is_empty() && !right.is_empty() && right.bytes().all(|b| b == b'0') {
            return left;
        }
    }
    s
}

#[inline]
fn parse_ascii_digits_u32(s: &str) -> Option<u32> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse::<u32>().ok()
}

/// Parse a 5-digit US ZCTA / ZIP code from messy string representations:
/// - `"02138"`, `"2138"`, `"00601"`, `"601"`
/// - `"02138-1234"`, `"02138 1234"`, `"021381234"` (9-digit ZIP+4)
/// - `"2138.0"` (float-encoded CSV/Excel)
pub fn parse_zip(raw: &str) -> Option<u32> {
    let mut s = trim_quotes_and_ws(raw);
    if s.is_empty() {
        return None;
    }
    s = strip_float_zero_suffix(s);

    // Handle ZIP+4 with hyphen or whitespace: "02138-1234" or "02138 1234"
    if let Some(sep) = s.find(['-', ' ', '\t']) {
        let left = s[..sep].trim();
        let right = s[sep + 1..].trim();
        if !right.is_empty() && (right.len() != 4 || !right.bytes().all(|b| b.is_ascii_digit())) {
            return None;
        }
        s = left;
    }

    if !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }

    // Handle unhyphenated 9-digit ZIP+4 ("021381234")
    if s.len() == 9 {
        s = &s[..5];
    }

    if !(3..=5).contains(&s.len()) {
        return None;
    }

    let val = s.parse::<u32>().ok()?;
    (1..=99_999).contains(&val).then_some(val)
}

/// Parse a US County FIPS code:
/// - 5-digit (`"06037"`, `"37063"`) or 4-digit unpadded (`"6037"`, `"6037.0"`)
/// - Census GEOID prefix (`"0500000US06037"`, `"05000US06037"`)
/// - 1..=3 digit intra-state FIPS combined with `state_fips` (`"063"` + `"NC"` -> `37063`)
pub fn parse_county(raw: &str, state_fips: Option<u32>) -> Option<u32> {
    let mut s = trim_quotes_and_ws(raw);
    if s.is_empty() {
        return None;
    }

    // Handle Census GEOID prefix like "0500000US06037" or "05000US06037"
    let mut had_us_prefix = false;
    if let Some(us_idx) = s.rfind("US").or_else(|| s.rfind("us")) {
        let prefix = &s[..us_idx];
        if prefix.is_empty() || prefix.bytes().all(|b| b.is_ascii_digit()) {
            if prefix.starts_with("040") {
                return None;
            }
            s = &s[us_idx + 2..];
            had_us_prefix = true;
        }
    }

    s = strip_float_zero_suffix(s);
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }

    match s.len() {
        4 | 5 => {
            let val = s.parse::<u32>().ok()?;
            (1001..=72_153).contains(&val).then_some(val)
        }
        1..=3 if !had_us_prefix => {
            let st = state_fips?;
            if !(1..=72).contains(&st) {
                return None;
            }
            let sub = s.parse::<u32>().ok()?;
            if (1..=999).contains(&sub) {
                Some(st * 1000 + sub)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Parse US State / DC / Puerto Rico FIPS from 2-letter USPS code, FIPS digits, GEOID, or name.
pub fn parse_state_fips(raw: &str) -> Option<u32> {
    let mut s = trim_quotes_and_ws(raw);
    if s.is_empty() {
        return None;
    }

    if s.len() >= 4 && s[..3].eq_ignore_ascii_case("us-") {
        s = &s[3..];
    } else if let Some(us_idx) = s.rfind("US").or_else(|| s.rfind("us")) {
        let prefix = &s[..us_idx];
        if prefix.bytes().all(|b| b.is_ascii_digit()) && !prefix.is_empty() {
            s = &s[us_idx + 2..];
        }
    }

    s = strip_float_zero_suffix(s);
    if let Some(num) = parse_ascii_digits_u32(s) {
        return (1..=72).contains(&num).then_some(num);
    }

    // Normalize ASCII letters only (lowercased, stripping spaces, dots, commas, hyphens)
    let mut buf = [0u8; 40];
    let mut n = 0usize;
    for b in s.bytes() {
        if b.is_ascii_alphabetic() {
            if n >= buf.len() {
                return None;
            }
            buf[n] = b.to_ascii_lowercase();
            n += 1;
        } else if !matches!(b, b' ' | b'.' | b',' | b'-' | b'_') {
            return None;
        }
    }
    let key = std::str::from_utf8(&buf[..n]).ok()?;

    match key {
        "al" | "alabama" => Some(1),
        "ak" | "alaska" => Some(2),
        "az" | "arizona" => Some(4),
        "ar" | "arkansas" => Some(5),
        "ca" | "california" => Some(6),
        "co" | "colorado" => Some(8),
        "ct" | "connecticut" => Some(9),
        "de" | "delaware" => Some(10),
        "dc" | "districtofcolumbia" | "washingtondc" => Some(11),
        "fl" | "florida" => Some(12),
        "ga" | "georgia" => Some(13),
        "hi" | "hawaii" => Some(15),
        "id" | "idaho" => Some(16),
        "il" | "illinois" => Some(17),
        "in" | "indiana" => Some(18),
        "ia" | "iowa" => Some(19),
        "ks" | "kansas" => Some(20),
        "ky" | "kentucky" => Some(21),
        "la" | "louisiana" => Some(22),
        "me" | "maine" => Some(23),
        "md" | "maryland" => Some(24),
        "ma" | "massachusetts" => Some(25),
        "mi" | "michigan" => Some(26),
        "mn" | "minnesota" => Some(27),
        "ms" | "mississippi" => Some(28),
        "mo" | "missouri" => Some(29),
        "mt" | "montana" => Some(30),
        "ne" | "nebraska" => Some(31),
        "nv" | "nevada" => Some(32),
        "nh" | "newhampshire" => Some(33),
        "nj" | "newjersey" => Some(34),
        "nm" | "newmexico" => Some(35),
        "ny" | "newyork" => Some(36),
        "nc" | "northcarolina" => Some(37),
        "nd" | "northdakota" => Some(38),
        "oh" | "ohio" => Some(39),
        "ok" | "oklahoma" => Some(40),
        "or" | "oregon" => Some(41),
        "pa" | "pennsylvania" => Some(42),
        "ri" | "rhodeisland" => Some(44),
        "sc" | "southcarolina" => Some(45),
        "sd" | "southdakota" => Some(46),
        "tn" | "tennessee" => Some(47),
        "tx" | "texas" => Some(48),
        "ut" | "utah" => Some(49),
        "vt" | "vermont" => Some(50),
        "va" | "virginia" => Some(51),
        "wa" | "washington" => Some(53),
        "wv" | "westvirginia" => Some(54),
        "wi" | "wisconsin" => Some(55),
        "wy" | "wyoming" => Some(56),
        "pr" | "puertorico" => Some(72),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_embedded_geo_counts_and_spot_checks() {
        let g = global_geo();
        assert_eq!(g.state_count(), 52);
        assert_eq!(g.county_count(), 3221);
        assert_eq!(g.zcta_count(), 33615);

        // California (FIPS 06)
        let ca = g.lookup(None, None, Some("CA")).unwrap();
        assert_eq!(ca.level, GeoLevel::State);
        assert_eq!(ca.record.key, 6);
        assert_eq!(ca.record.pop18, 30_827_105);
        assert_eq!(ca.formatted_code(), "06");

        // Full state name & numeric FIPS & GEOID
        assert_eq!(g.lookup(None, None, Some("North Carolina")).unwrap().record.key, 37);
        assert_eq!(g.lookup(None, None, Some("06")).unwrap().record.key, 6);
        assert_eq!(g.lookup(None, None, Some("6.0")).unwrap().record.key, 6);
        assert_eq!(g.lookup(None, None, Some("0400000US37")).unwrap().record.key, 37);
        assert_eq!(g.lookup(None, None, Some("District of Columbia")).unwrap().record.key, 11);
        assert_eq!(g.lookup(None, None, Some("PR")).unwrap().record.key, 72);

        // Durham County, NC (37063) & 3-digit intra-state wru-style county ("063" + "NC")
        let durham = g.lookup(None, Some("37063"), None).unwrap();
        assert_eq!(durham.level, GeoLevel::County);
        assert_eq!(durham.record.pop18, 259_565);
        let durham_wru = g.lookup(None, Some("063"), Some("NC")).unwrap();
        assert_eq!(durham_wru.level, GeoLevel::County);
        assert_eq!(durham_wru.record.key, 37063);

        // Los Angeles County unpadded integer string ("6037") & GEOID
        let la = g.lookup(None, Some("6037"), None).unwrap();
        assert_eq!(la.record.key, 6037);
        assert_eq!(la.record.pop18, 7_959_791);
        assert_eq!(g.lookup(None, Some("0500000US06037"), None).unwrap().record.key, 6037);

        // ZCTAs: Cambridge MA ("02138"), ZIP+4, unpadded, Puerto Rico ("00601"), Beverly Hills
        let harvard = g.lookup(Some("02138-1234"), None, None).unwrap();
        assert_eq!(harvard.level, GeoLevel::Zip);
        assert_eq!(harvard.record.key, 2138);
        assert_eq!(harvard.record.pop18, 34_063);
        assert_eq!(harvard.formatted_code(), "02138");

        assert_eq!(g.lookup(Some("2138.0"), None, None).unwrap().record.key, 2138);
        assert_eq!(g.lookup(Some("021381234"), None, None).unwrap().record.key, 2138);
        assert_eq!(g.lookup(Some("601"), None, None).unwrap().record.key, 601);

        // Hierarchical fallback: invalid ZCTA -> valid county -> valid state
        let fb_county = g.lookup(Some("99999"), Some("37063"), Some("NC")).unwrap();
        assert_eq!(fb_county.level, GeoLevel::County);
        assert_eq!(fb_county.record.key, 37063);

        let fb_state = g.lookup(Some("00000"), Some("99999"), Some("NC")).unwrap();
        assert_eq!(fb_state.level, GeoLevel::State);
        assert_eq!(fb_state.record.key, 37);

        assert!(g.lookup(Some("invalid"), Some("bad"), Some("ZZ")).is_none());
    }

    #[test]
    fn test_smoothed_probs_sum_to_one_and_eliminate_zeros() {
        let g = global_geo();
        let rec = g.get_zcta(601).unwrap();
        let raw = rec.raw_probs_f64();
        let sm = rec.smoothed_probs(DEFAULT_SMOOTHING_ALPHA);
        let sum_raw: f64 = raw.iter().sum();
        let sum_sm: f64 = sm.iter().sum();
        assert!((sum_raw - 1.0).abs() < 1e-10);
        assert!((sum_sm - 1.0).abs() < 1e-10);
        assert!(sm.iter().all(|&p| p > 0.0));

        assert_eq!(rec.smoothed_probs(0.0), raw);
        assert_eq!(rec.smoothed_probs(-1.0), raw);
        assert_eq!(rec.smoothed_probs(f64::NAN), raw);
        assert_eq!(rec.smoothed_probs(f64::INFINITY), PI_US_18PLUS);
    }

    #[test]
    fn test_geo_parsing_edge_cases() {
        let g = global_geo();
        assert_eq!(parse_zip("  \"02138-1234\"  "), Some(2138));
        assert_eq!(parse_zip("02138 1234"), Some(2138));
        assert_eq!(parse_zip("601.00"), Some(601));
        assert_eq!(parse_zip("2024-01"), None);
        assert_eq!(parse_zip("00000"), None);
        assert_eq!(parse_zip("12"), None);
        assert_eq!(parse_zip("NaN"), None);

        // State GEOID must not be parsed as intra-state county
        assert_eq!(parse_county("0400000US37", Some(37)), None);
        assert_eq!(parse_county("63.0", Some(37)), Some(37063));
        assert_eq!(parse_county("000", Some(37)), None);
        assert_eq!(parse_county("063", None), None);

        assert_eq!(parse_state_fips("D.C."), Some(11));
        assert_eq!(parse_state_fips("Washington, D.C."), Some(11));
        assert_eq!(parse_state_fips("US-NC"), Some(37));
        assert_eq!(parse_state_fips("NE"), Some(31));
        assert_eq!(parse_state_fips("NA"), None);
        assert_eq!(parse_state_fips("0500000US06037"), None);
        assert_eq!(g.parse_state("03"), None);
    }
}
