//! Embedded 2020 US Census DHC Table P11 (Voting-Age 18+), Tracts (`N2DTRK01`),
//! Sex-by-Age-by-Race Table P12 (`N2DP1201`), and on-demand per-state Block/Block-Group
//! disk cache (`N2DBLK01`).
//!
//! Runs offline with no API key, network calls, or heap allocations on lookup:
//! - Embeds `assets/geo_census2020.bin` (`N2DGEO01`, ~576 KB) directly via `include_bytes!`.
//! - Embeds `assets/geo_tracts2020.bin.zlib` (`N2DTRK01`, 84,761 inhabited Census tracts) and
//!   `assets/geo_p12_2020.bin.zlib` (`N2DP1201`, National + 52 States + 3,221 Counties),
//!   lazily decompressed once via `flate2::read::ZlibDecoder` in `OnceLock` on first use.
//! - Supports optional on-demand `<cache_dir>/<fips_2>.n2dblk` (`N2DBLK01`) disk cache
//!   for Block Groups (`150`) and Blocks (`750`) via `RwLock<AHashMap<...>>`.
//! - Covers 52 States/DC/PR (`040`), 3,221 Counties (`050`), 33,615 inhabited 5-digit
//!   ZCTAs (`860`), and 84,761 inhabited Tracts (`140`).
//! - Uses O(1) direct-indexed tables for States (`[u16; 73]`) and ZCTAs (`[u16; 100_000]`),
//!   plus L1/L2-resident binary search for Counties, Tracts, Block Groups, and Blocks.
//! - Supports hierarchical fallback `block -> block_group -> tract -> zip -> county -> state`
//!   and messy real-world inputs (unpadded integers, ZIP+4, float strings like `"2138.0"`,
//!   Census GEOID prefixes, `wru`-style split fields, full state names, and 2-letter USPS codes).

use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock, RwLock};

use ahash::AHashMap;
use flate2::read::ZlibDecoder;

/// Embedded `N2DGEO01` binary compiled from US Census 2020 DHC Table P11.
static EMBEDDED_GEO_BIN: &[u8] = include_bytes!("../assets/geo_census2020.bin");

/// Embedded zlib-compressed `N2DTRK01` binary compiled from US Census 2020 PL 94-171 Table P4.
static EMBEDDED_TRACTS_ZLIB: &[u8] = include_bytes!("../assets/geo_tracts2020.bin.zlib");

/// Embedded zlib-compressed `N2DP1201` binary compiled from US Census 2020 DHC Tables P12H-P12O.
static EMBEDDED_P12_ZLIB: &[u8] = include_bytes!("../assets/geo_p12_2020.bin.zlib");

static GLOBAL_GEO: OnceLock<GeoTable> = OnceLock::new();
static GLOBAL_TRACTS: OnceLock<TractTable> = OnceLock::new();
static GLOBAL_P12: OnceLock<P12Table> = OnceLock::new();
static BLOCK_CACHE: OnceLock<RwLock<BlockCacheState>> = OnceLock::new();

const MAGIC: &[u8; 8] = b"N2DGEO01";
const TRK_MAGIC: &[u8; 8] = b"N2DTRK01";
const BLK_MAGIC: &[u8; 8] = b"N2DBLK01";
const P12_MAGIC: &[u8; 8] = b"N2DP1201";

const FORMAT_VERSION: u32 = 1;
const HEADER_BYTES: usize = 32;
const RECORD_BYTES: usize = 16;

const TRK_HEADER_BYTES: usize = 20;
const BLK_HEADER_BYTES: usize = 24;
const U64_RECORD_BYTES: usize = 20;

const P12_HEADER_BYTES: usize = 20;
const P12_STATE_CELLS: usize = 230;
const P12_COUNTY_CELLS: usize = 100;
const P12_STATE_RECORD_BYTES: usize = 8 + P12_STATE_CELLS * 2;
const P12_COUNTY_RECORD_BYTES: usize = 8 + P12_COUNTY_CELLS * 2;
const P12_EPS: f64 = 1e-4;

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

/// Binary sex category for Census 2020 DHC Table P12 likelihood conditioning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Sex {
    Male,
    Female,
}

/// Granularity level at which a geography lookup matched.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GeoLevel {
    Block,
    BlockGroup,
    Tract,
    Zip,
    County,
    State,
    None,
}

impl GeoLevel {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Block => "block",
            Self::BlockGroup => "block_group",
            Self::Tract => "tract",
            Self::Zip => "zip",
            Self::County => "county",
            Self::State => "state",
            Self::None => "none",
        }
    }
}

/// Compact in-memory representation of one Census 2020 voting-age (18+) record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GeoRecord {
    pub key: u64,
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

/// Result of resolving `(zip, county, state, tract, block_group, block)` against Census 2020 tables.
#[derive(Debug, Clone, Copy)]
pub struct GeoMatch {
    pub level: GeoLevel,
    pub record: GeoRecord,
    pub state_fips: Option<u32>,
    pub county_fips: Option<u32>,
}

impl GeoMatch {
    /// Canonical zero-padded Census code:
    /// - `"06"` (State, 2 digits)
    /// - `"02138"` / `"06037"` (ZCTA / County, 5 digits)
    /// - `"37063000400"` (Tract, 11 digits)
    /// - `"370630004003"` (Block Group, 12 digits)
    /// - `"370630004003001"` (Block, 15 digits)
    pub fn formatted_code(&self) -> String {
        match self.level {
            GeoLevel::Block => format!("{:015}", self.record.key),
            GeoLevel::BlockGroup => format!("{:012}", self.record.key),
            GeoLevel::Tract => format!("{:011}", self.record.key),
            GeoLevel::Zip | GeoLevel::County => format!("{:05}", self.record.key),
            GeoLevel::State => format!("{:02}", self.record.key),
            GeoLevel::None => String::new(),
        }
    }
}

fn decompress_zlib(raw: &[u8]) -> Result<Vec<u8>, String> {
    let mut decoder = ZlibDecoder::new(raw);
    let mut out = Vec::with_capacity(raw.len().saturating_mul(3));
    decoder
        .read_to_end(&mut out)
        .map_err(|e| format!("zlib decompression failed: {e}"))?;
    Ok(out)
}

fn read_u64_geo_section(
    raw: &[u8],
    offset: &mut usize,
    count: usize,
) -> Result<Vec<GeoRecord>, String> {
    let mut out = Vec::with_capacity(count);
    let mut prev_key = 0u64;
    for idx in 0..count {
        let s = &raw[*offset..*offset + U64_RECORD_BYTES];
        *offset += U64_RECORD_BYTES;
        let key = u64::from_le_bytes(s[0..8].try_into().unwrap());
        let pop18 = u32::from_le_bytes(s[8..12].try_into().unwrap());
        let q0 = u16::from_le_bytes(s[12..14].try_into().unwrap());
        let q1 = u16::from_le_bytes(s[14..16].try_into().unwrap());
        let q2 = u16::from_le_bytes(s[16..18].try_into().unwrap());
        let q3 = u16::from_le_bytes(s[18..20].try_into().unwrap());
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
}

/// Embedded 2020 US Census DHC Table P11 lookup structure (`N2DGEO01`).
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
            let mut prev_key = 0u64;
            for idx in 0..count {
                let s = &raw[offset..offset + RECORD_BYTES];
                offset += RECORD_BYTES;
                let key = u32::from_le_bytes(s[0..4].try_into().unwrap()) as u64;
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
        let key = fips as u64;
        self.counties
            .binary_search_by_key(&key, |r| r.key)
            .ok()
            .map(|idx| &self.counties[idx])
    }

    #[inline]
    pub fn get_zcta(&self, zcta: u32) -> Option<&GeoRecord> {
        let idx = *self.zcta_index.get(zcta as usize)?;
        (idx != SENTINEL_U16).then(|| &self.zctas[idx as usize])
    }

    /// Hierarchical lookup: `block -> block_group -> tract -> zip -> county -> state`.
    /// Also supports `wru`-style split fields (`county="063"` + `state="NC"`,
    /// `tract="004000"` + `county`, `block_group="3"` + `tract`, `block="3001"` + `tract`).
    #[inline]
    pub fn lookup(
        &self,
        zip: Option<&str>,
        county: Option<&str>,
        state: Option<&str>,
        tract: Option<&str>,
        block_group: Option<&str>,
        block: Option<&str>,
    ) -> Option<GeoMatch> {
        let state_fips_hint = state.and_then(|s| self.parse_state(s));
        let county_fips_hint = county.and_then(|c| parse_county(c, state_fips_hint));
        let valid_county_fips = county_fips_hint.filter(|&c| self.get_county(c).is_some());
        let valid_state_fips = valid_county_fips.map(|c| c / 1000).or(state_fips_hint);

        if block.is_some() || block_group.is_some() || tract.is_some() {
            let tract_fips_hint = tract.and_then(|t| parse_tract(t, county_fips_hint));
            let bg_fips_hint = block_group.and_then(|bg| parse_block_group(bg, tract_fips_hint));
            let tract_for_block = tract_fips_hint.or_else(|| bg_fips_hint.map(|bg| bg / 10));
            let block_fips_hint = block.and_then(|b| parse_block(b, tract_for_block));

            if let Some(bfips) = block_fips_hint {
                let st = (bfips / 10_000_000_000_000) as u32;
                if let Some(tbl) = get_state_block_table(st) {
                    if let Some(rec) = tbl.get_block(bfips) {
                        return Some(GeoMatch {
                            level: GeoLevel::Block,
                            record: rec,
                            state_fips: Some(st),
                            county_fips: Some((bfips / 10_000_000_000) as u32),
                        });
                    }
                }
            }

            if let Some(bgfips) = bg_fips_hint {
                let st = (bgfips / 10_000_000_000) as u32;
                if let Some(tbl) = get_state_block_table(st) {
                    if let Some(rec) = tbl.get_block_group(bgfips) {
                        return Some(GeoMatch {
                            level: GeoLevel::BlockGroup,
                            record: rec,
                            state_fips: Some(st),
                            county_fips: Some((bgfips / 10_000_000) as u32),
                        });
                    }
                }
            }

            if let Some(tfips) = tract_fips_hint {
                if let Some(rec) = global_tracts().get_tract(tfips) {
                    return Some(GeoMatch {
                        level: GeoLevel::Tract,
                        record: rec,
                        state_fips: Some((tfips / 1_000_000_000) as u32),
                        county_fips: Some((tfips / 1_000_000) as u32),
                    });
                }
            }
        }

        if let Some(raw_zip) = zip {
            if let Some(zkey) = parse_zip(raw_zip) {
                if let Some(rec) = self.get_zcta(zkey) {
                    return Some(GeoMatch {
                        level: GeoLevel::Zip,
                        record: *rec,
                        state_fips: valid_state_fips,
                        county_fips: valid_county_fips,
                    });
                }
            }
        }

        if let Some(ckey) = valid_county_fips {
            if let Some(rec) = self.get_county(ckey) {
                return Some(GeoMatch {
                    level: GeoLevel::County,
                    record: *rec,
                    state_fips: Some(ckey / 1000),
                    county_fips: Some(ckey),
                });
            }
        }

        if let Some(sfips) = state_fips_hint {
            if let Some(rec) = self.get_state(sfips) {
                return Some(GeoMatch {
                    level: GeoLevel::State,
                    record: *rec,
                    state_fips: Some(sfips),
                    county_fips: None,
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
        self.get_state(fips).map(|r| r.key as u32)
    }
}

/// Embedded 2020 US Census Tract lookup table (`N2DTRK01`).
pub struct TractTable {
    tracts: Vec<GeoRecord>,
}

impl TractTable {
    /// Parse uncompressed `N2DTRK01` bytes into memory.
    pub fn from_bytes(raw: &[u8]) -> Result<Self, String> {
        if raw.len() < TRK_HEADER_BYTES {
            return Err(format!("tract binary too short: {} bytes", raw.len()));
        }
        if &raw[0..8] != TRK_MAGIC {
            return Err("invalid tract binary magic header".to_string());
        }
        let version = u32::from_le_bytes(raw[8..12].try_into().unwrap());
        if version != FORMAT_VERSION {
            return Err(format!("unsupported tract binary version: {version}"));
        }
        let n_tracts = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
        let expected_len = n_tracts
            .checked_mul(U64_RECORD_BYTES)
            .and_then(|v| v.checked_add(TRK_HEADER_BYTES))
            .ok_or_else(|| "tract binary byte size overflow".to_string())?;
        if raw.len() != expected_len {
            return Err(format!(
                "tract binary size mismatch: got {}, expected {}",
                raw.len(),
                expected_len
            ));
        }
        let mut offset = TRK_HEADER_BYTES;
        let tracts = read_u64_geo_section(raw, &mut offset, n_tracts)?;
        Ok(Self { tracts })
    }

    /// Decompress and parse zlib-compressed `N2DTRK01` bytes.
    pub fn from_zlib(compressed: &[u8]) -> Result<Self, String> {
        let raw = decompress_zlib(compressed)?;
        Self::from_bytes(&raw)
    }

    #[inline]
    pub fn tract_count(&self) -> usize {
        self.tracts.len()
    }

    #[inline]
    pub fn get_tract(&self, fips: u64) -> Option<GeoRecord> {
        self.tracts
            .binary_search_by_key(&fips, |r| r.key)
            .ok()
            .map(|idx| self.tracts[idx])
    }
}

/// On-demand per-state Block Group (`150`) and Block (`750`) lookup table (`N2DBLK01`).
pub struct StateBlockTable {
    pub state_fips: u32,
    block_groups: Vec<GeoRecord>,
    blocks: Vec<GeoRecord>,
}

impl StateBlockTable {
    /// Parse `N2DBLK01` binary bytes into memory.
    pub fn from_bytes(raw: &[u8], expected_state: Option<u32>) -> Result<Self, String> {
        if raw.len() < BLK_HEADER_BYTES {
            return Err(format!("block cache too short: {} bytes", raw.len()));
        }
        if &raw[0..8] != BLK_MAGIC {
            return Err("invalid block cache magic header".to_string());
        }
        let version = u32::from_le_bytes(raw[8..12].try_into().unwrap());
        if version != FORMAT_VERSION {
            return Err(format!("unsupported block cache version: {version}"));
        }
        let state_fips = u32::from_le_bytes(raw[12..16].try_into().unwrap());
        if let Some(exp) = expected_state {
            if state_fips != exp {
                return Err(format!(
                    "block cache state FIPS mismatch: got {state_fips}, expected {exp}"
                ));
            }
        }
        let n_bgs = u32::from_le_bytes(raw[16..20].try_into().unwrap()) as usize;
        let n_blocks = u32::from_le_bytes(raw[20..24].try_into().unwrap()) as usize;
        let total = n_bgs
            .checked_add(n_blocks)
            .ok_or_else(|| "block cache record count overflow".to_string())?;
        let expected_len = total
            .checked_mul(U64_RECORD_BYTES)
            .and_then(|v| v.checked_add(BLK_HEADER_BYTES))
            .ok_or_else(|| "block cache byte size overflow".to_string())?;
        if raw.len() != expected_len {
            return Err(format!(
                "block cache size mismatch: got {}, expected {}",
                raw.len(),
                expected_len
            ));
        }

        let mut offset = BLK_HEADER_BYTES;
        let block_groups = read_u64_geo_section(raw, &mut offset, n_bgs)?;
        let blocks = read_u64_geo_section(raw, &mut offset, n_blocks)?;

        Ok(Self {
            state_fips,
            block_groups,
            blocks,
        })
    }

    #[inline]
    pub fn block_group_count(&self) -> usize {
        self.block_groups.len()
    }

    #[inline]
    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    #[inline]
    pub fn get_block_group(&self, fips: u64) -> Option<GeoRecord> {
        self.block_groups
            .binary_search_by_key(&fips, |r| r.key)
            .ok()
            .map(|idx| self.block_groups[idx])
    }

    #[inline]
    pub fn get_block(&self, fips: u64) -> Option<GeoRecord> {
        self.blocks
            .binary_search_by_key(&fips, |r| r.key)
            .ok()
            .map(|idx| self.blocks[idx])
    }
}

#[derive(Default)]
struct BlockCacheState {
    custom_dir: Option<PathBuf>,
    last_resolved_dir: Option<PathBuf>,
    states: AHashMap<u32, Option<Arc<StateBlockTable>>>,
}

fn block_cache_lock() -> &'static RwLock<BlockCacheState> {
    BLOCK_CACHE.get_or_init(|| RwLock::new(BlockCacheState::default()))
}

/// Resolve the default block cache directory from `$NAME2DEMO_GEO_CACHE` or `~/.cache/name2demo/geo`.
pub fn default_geo_cache_dir() -> PathBuf {
    if let Some(env_dir) = std::env::var_os("NAME2DEMO_GEO_CACHE") {
        if !env_dir.is_empty() {
            return PathBuf::from(env_dir);
        }
    }
    if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
        if !home.is_empty() {
            return PathBuf::from(home)
                .join(".cache")
                .join("name2demo")
                .join("geo");
        }
    }
    PathBuf::from(".cache").join("name2demo").join("geo")
}

fn resolve_cache_dir_from(custom_dir: &Option<PathBuf>) -> PathBuf {
    match custom_dir {
        Some(p) => p.clone(),
        None => default_geo_cache_dir(),
    }
}

/// Return the currently active block-cache directory.
pub fn get_geo_cache_dir() -> PathBuf {
    let guard = block_cache_lock()
        .read()
        .expect("block cache RwLock poisoned");
    resolve_cache_dir_from(&guard.custom_dir)
}

/// Override the on-demand `N2DBLK01` disk cache directory (or pass `None` to restore the default),
/// invalidating any cached in-memory state tables.
pub fn set_geo_cache_dir(dir: Option<PathBuf>) {
    let clean = dir.filter(|p| !p.as_os_str().is_empty());
    let mut guard = block_cache_lock()
        .write()
        .expect("block cache RwLock poisoned");
    guard.custom_dir = clean;
    guard.last_resolved_dir = None;
    guard.states.clear();
}

/// Clear the in-memory `N2DBLK01` per-state cache so subsequent lookups reload from disk.
pub fn clear_geo_cache() {
    let mut guard = block_cache_lock()
        .write()
        .expect("block cache RwLock poisoned");
    guard.last_resolved_dir = None;
    guard.states.clear();
}

fn load_state_block_table_from_dir(dir: &Path, state_fips: u32) -> Option<Arc<StateBlockTable>> {
    let path = dir.join(format!("{state_fips:02}.n2dblk"));
    let raw = std::fs::read(path).ok()?;
    let tbl = StateBlockTable::from_bytes(&raw, Some(state_fips)).ok()?;
    Some(Arc::new(tbl))
}

/// Load (and cache in memory) the `N2DBLK01` block/block-group table for `state_fips`, if present on disk.
pub fn get_state_block_table(state_fips: u32) -> Option<Arc<StateBlockTable>> {
    if !(1..=72).contains(&state_fips) {
        return None;
    }

    let dir = {
        let guard = block_cache_lock()
            .read()
            .expect("block cache RwLock poisoned");
        let resolved = resolve_cache_dir_from(&guard.custom_dir);
        if guard.last_resolved_dir.as_ref() == Some(&resolved) {
            if let Some(entry) = guard.states.get(&state_fips) {
                return entry.clone();
            }
        }
        resolved
    };

    // Perform file I/O outside the lock so concurrent states do not block each other.
    let loaded = load_state_block_table_from_dir(&dir, state_fips);

    let mut guard = block_cache_lock()
        .write()
        .expect("block cache RwLock poisoned");
    let current_dir = resolve_cache_dir_from(&guard.custom_dir);
    if current_dir != dir {
        // Directory changed concurrently; reload once from the current directory.
        guard.states.clear();
        guard.last_resolved_dir = Some(current_dir.clone());
        let reloaded = load_state_block_table_from_dir(&current_dir, state_fips);
        guard.states.insert(state_fips, reloaded.clone());
        return reloaded;
    }
    if guard.last_resolved_dir.as_ref() != Some(&dir) {
        guard.states.clear();
        guard.last_resolved_dir = Some(dir);
    }
    guard
        .states
        .entry(state_fips)
        .or_insert(loaded)
        .clone()
}

#[derive(Debug, Clone)]
struct StateP12Record {
    key: u32,
    #[allow(dead_code)]
    pop: u32,
    q: [u16; P12_STATE_CELLS],
}

#[derive(Debug, Clone)]
struct CountyP12Record {
    key: u32,
    #[allow(dead_code)]
    pop: u32,
    q: [u16; P12_COUNTY_CELLS],
}

#[inline]
const fn age_to_bin23(age: i32) -> usize {
    match age {
        0..=4 => 0,
        5..=9 => 1,
        10..=14 => 2,
        15..=17 => 3,
        18..=19 => 4,
        20 => 5,
        21 => 6,
        22..=24 => 7,
        25..=29 => 8,
        30..=34 => 9,
        35..=39 => 10,
        40..=44 => 11,
        45..=49 => 12,
        50..=54 => 13,
        55..=59 => 14,
        60..=61 => 15,
        62..=64 => 16,
        65..=66 => 17,
        67..=69 => 18,
        70..=74 => 19,
        75..=79 => 20,
        80..=84 => 21,
        _ => 22,
    }
}

#[inline]
const fn age_to_bin10(age: i32) -> usize {
    match age {
        0..=17 => 0,
        18..=24 => 1,
        25..=29 => 2,
        30..=34 => 3,
        35..=44 => 4,
        45..=54 => 5,
        55..=64 => 6,
        65..=74 => 7,
        75..=84 => 8,
        _ => 9,
    }
}

#[inline]
fn compute_p12_likelihood(
    q: &[u16],
    stride: usize,
    n_bins: usize,
    age_bin: Option<usize>,
    sex: Option<Sex>,
    eps: f64,
) -> [f64; 5] {
    let mut out = [0.0f64; 5];
    for (r, slot) in out.iter_mut().enumerate() {
        let base = r * stride;
        let raw = match (sex, age_bin) {
            (Some(s), Some(b)) => {
                let s_off = match s {
                    Sex::Male => 0,
                    Sex::Female => n_bins,
                };
                q[base + s_off + b] as f64
            }
            (None, Some(b)) => (q[base + b] as f64) + (q[base + n_bins + b] as f64),
            (Some(s), None) => {
                let s_off = match s {
                    Sex::Male => 0,
                    Sex::Female => n_bins,
                };
                q[base + s_off..base + s_off + n_bins]
                    .iter()
                    .map(|&v| v as f64)
                    .sum()
            }
            (None, None) => SCALE_U16 as f64,
        };
        *slot = (raw * INV_SCALE_U16).max(eps);
    }
    out
}

/// Embedded 2020 US Census DHC Table P12 (`P12H-P12O`) Sex-by-Age-by-Race likelihood table (`N2DP1201`).
pub struct P12Table {
    states: Vec<StateP12Record>,
    counties: Vec<CountyP12Record>,
    state_index: [u16; 73],
}

impl P12Table {
    /// Parse uncompressed `N2DP1201` bytes into memory.
    pub fn from_bytes(raw: &[u8]) -> Result<Self, String> {
        if raw.len() < P12_HEADER_BYTES {
            return Err(format!("p12 binary too short: {} bytes", raw.len()));
        }
        if &raw[0..8] != P12_MAGIC {
            return Err("invalid p12 binary magic header".to_string());
        }
        let version = u32::from_le_bytes(raw[8..12].try_into().unwrap());
        if version != FORMAT_VERSION {
            return Err(format!("unsupported p12 binary version: {version}"));
        }
        let n_states = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
        let n_counties = u32::from_le_bytes(raw[16..20].try_into().unwrap()) as usize;

        let states_bytes = n_states
            .checked_mul(P12_STATE_RECORD_BYTES)
            .ok_or_else(|| "p12 states byte size overflow".to_string())?;
        let counties_bytes = n_counties
            .checked_mul(P12_COUNTY_RECORD_BYTES)
            .ok_or_else(|| "p12 counties byte size overflow".to_string())?;
        let expected_len = P12_HEADER_BYTES
            .checked_add(states_bytes)
            .and_then(|v| v.checked_add(counties_bytes))
            .ok_or_else(|| "p12 total byte size overflow".to_string())?;
        if raw.len() != expected_len {
            return Err(format!(
                "p12 binary size mismatch: got {}, expected {}",
                raw.len(),
                expected_len
            ));
        }

        let mut offset = P12_HEADER_BYTES;
        let mut states = Vec::with_capacity(n_states);
        let mut prev_state = 0u32;
        for idx in 0..n_states {
            let s = &raw[offset..offset + P12_STATE_RECORD_BYTES];
            offset += P12_STATE_RECORD_BYTES;
            let key = u32::from_le_bytes(s[0..4].try_into().unwrap());
            let pop = u32::from_le_bytes(s[4..8].try_into().unwrap());
            if idx > 0 && key <= prev_state {
                return Err(format!("non-ascending p12 state key {key} <= {prev_state}"));
            }
            prev_state = key;
            let mut q = [0u16; P12_STATE_CELLS];
            for (i, slot) in q.iter_mut().enumerate() {
                let o = 8 + i * 2;
                *slot = u16::from_le_bytes(s[o..o + 2].try_into().unwrap());
            }
            states.push(StateP12Record { key, pop, q });
        }

        let mut counties = Vec::with_capacity(n_counties);
        let mut prev_county = 0u32;
        for idx in 0..n_counties {
            let s = &raw[offset..offset + P12_COUNTY_RECORD_BYTES];
            offset += P12_COUNTY_RECORD_BYTES;
            let key = u32::from_le_bytes(s[0..4].try_into().unwrap());
            let pop = u32::from_le_bytes(s[4..8].try_into().unwrap());
            if idx > 0 && key <= prev_county {
                return Err(format!(
                    "non-ascending p12 county key {key} <= {prev_county}"
                ));
            }
            prev_county = key;
            let mut q = [0u16; P12_COUNTY_CELLS];
            for (i, slot) in q.iter_mut().enumerate() {
                let o = 8 + i * 2;
                *slot = u16::from_le_bytes(s[o..o + 2].try_into().unwrap());
            }
            counties.push(CountyP12Record { key, pop, q });
        }

        let mut state_index = [SENTINEL_U16; 73];
        for (i, rec) in states.iter().enumerate() {
            if (rec.key as usize) < state_index.len() {
                state_index[rec.key as usize] = i as u16;
            }
        }

        Ok(Self {
            states,
            counties,
            state_index,
        })
    }

    /// Decompress and parse zlib-compressed `N2DP1201` bytes.
    pub fn from_zlib(compressed: &[u8]) -> Result<Self, String> {
        let raw = decompress_zlib(compressed)?;
        Self::from_bytes(&raw)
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
    fn get_state(&self, fips: u32) -> Option<&StateP12Record> {
        let idx = *self.state_index.get(fips as usize)?;
        (idx != SENTINEL_U16).then(|| &self.states[idx as usize])
    }

    #[inline]
    fn get_county(&self, fips: u32) -> Option<&CountyP12Record> {
        self.counties
            .binary_search_by_key(&fips, |r| r.key)
            .ok()
            .map(|idx| &self.counties[idx])
    }

    /// Compute `L(age, sex | race, geo)` selecting `County P12 -> State P12 -> US National P12`.
    /// Applies a `1e-4` probability floor per race so sparse/zero cells never produce `0/0` NaNs.
    #[inline]
    pub fn likelihood(
        &self,
        state_fips: Option<u32>,
        county_fips: Option<u32>,
        age: Option<i32>,
        sex: Option<Sex>,
    ) -> Option<[f64; 5]> {
        let valid_age = age.filter(|&a| (0..=125).contains(&a));
        if valid_age.is_none() && sex.is_none() {
            return None;
        }

        if let Some(cfips) = county_fips {
            if let Some(rec) = self.get_county(cfips) {
                let bin = valid_age.map(age_to_bin10);
                return Some(compute_p12_likelihood(&rec.q, 20, 10, bin, sex, P12_EPS));
            }
        }

        let eff_state = state_fips.or_else(|| county_fips.map(|c| c / 1000));
        if let Some(sfips) = eff_state {
            if let Some(rec) = self.get_state(sfips) {
                let bin = valid_age.map(age_to_bin23);
                return Some(compute_p12_likelihood(&rec.q, 46, 23, bin, sex, P12_EPS));
            }
        }

        self.get_state(0).map(|rec| {
            let bin = valid_age.map(age_to_bin23);
            compute_p12_likelihood(&rec.q, 46, 23, bin, sex, P12_EPS)
        })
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

/// Global singleton `TractTable` lazily decompressed once from `assets/geo_tracts2020.bin.zlib`.
#[inline]
pub fn global_tracts() -> &'static TractTable {
    GLOBAL_TRACTS.get_or_init(|| {
        TractTable::from_zlib(EMBEDDED_TRACTS_ZLIB)
            .expect("embedded assets/geo_tracts2020.bin.zlib must be valid N2DTRK01")
    })
}

/// Global singleton `P12Table` lazily decompressed once from `assets/geo_p12_2020.bin.zlib`.
#[inline]
pub fn global_p12() -> &'static P12Table {
    GLOBAL_P12.get_or_init(|| {
        P12Table::from_zlib(EMBEDDED_P12_ZLIB)
            .expect("embedded assets/geo_p12_2020.bin.zlib must be valid N2DP1201")
    })
}

#[inline]
pub(crate) fn trim_quotes_and_ws(s: &str) -> &str {
    s.trim().trim_matches(|c| c == '"' || c == '\'').trim()
}

/// Strip trailing `.0`, `.00`, etc. on float-stringified integer codes (e.g. `"2138.0"` -> `"2138"`).
#[inline]
pub(crate) fn strip_float_zero_suffix(s: &str) -> &str {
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

#[inline]
fn is_valid_1digit_state_fips(st: u32) -> bool {
    matches!(st, 1 | 2 | 4 | 5 | 6 | 8 | 9)
}

#[inline]
fn strip_census_geoid_prefix<'a>(
    s: &'a str,
    reject_sumlev_prefixes: &[&str],
) -> Option<(&'a str, bool)> {
    if let Some(us_idx) = s.rfind("US").or_else(|| s.rfind("us")) {
        let prefix = &s[..us_idx];
        if prefix.is_empty() || prefix.bytes().all(|b| b.is_ascii_digit()) {
            for &rej in reject_sumlev_prefixes {
                if prefix.starts_with(rej) {
                    return None;
                }
            }
            return Some((&s[us_idx + 2..], true));
        }
    }
    Some((s, false))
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
    let s = trim_quotes_and_ws(raw);
    if s.is_empty() {
        return None;
    }

    let (mut s, had_us_prefix) =
        strip_census_geoid_prefix(s, &["040", "140", "150", "750", "860"])?;

    s = strip_float_zero_suffix(s);
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }

    match s.len() {
        4 | 5 => {
            if s.len() == 4 && s.starts_with('0') {
                return None;
            }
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

/// Parse a US Census Tract FIPS code (`u64`, 11 digits `SSCCCTTTTTT`):
/// - Full 11-digit (`"37063000400"`, `"01001020100"`)
/// - 10-digit unpadded integer string for states `01..=09` (`"1001020100"`, `"6037101110.0"`)
/// - Census GEOID prefix (`"1400000US37063000400"`)
/// - `wru`-style 1..=6 digit intra-county tract code combined with `county_fips` (`"004000"` + `37063`)
pub fn parse_tract(raw: &str, county_fips: Option<u32>) -> Option<u64> {
    let s = trim_quotes_and_ws(raw);
    if s.is_empty() {
        return None;
    }

    let (mut s, had_us_prefix) =
        strip_census_geoid_prefix(s, &["040", "050", "150", "750", "860"])?;

    s = strip_float_zero_suffix(s);
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }

    match s.len() {
        11 => {
            let val = s.parse::<u64>().ok()?;
            let st = (val / 1_000_000_000) as u32;
            let cty = (val / 1_000_000) as u32;
            ((1..=72).contains(&st) && (1001..=72_153).contains(&cty)).then_some(val)
        }
        10 if !s.starts_with('0') && !had_us_prefix => {
            let val = s.parse::<u64>().ok()?;
            let st = (val / 1_000_000_000) as u32;
            let cty = (val / 1_000_000) as u32;
            (is_valid_1digit_state_fips(st) && (1001..=9999).contains(&cty)).then_some(val)
        }
        1..=6 if !had_us_prefix => {
            let cty = county_fips?;
            if !(1001..=72_153).contains(&cty) {
                return None;
            }
            let sub = s.parse::<u64>().ok()?;
            if (1..=999_999).contains(&sub) {
                Some((cty as u64) * 1_000_000 + sub)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Parse a US Census Block Group FIPS code (`u64`, 12 digits `SSCCCTTTTTTG`):
/// - Full 12-digit (`"370630004003"`, `"010010201001"`)
/// - 11-digit unpadded integer string for states `01..=09` (`"60371011101"`, `"10010201001.0"`)
/// - Census GEOID prefix (`"1500000US370630004003"`)
/// - `wru`-style 1-digit intra-tract block group combined with `tract_fips` (`"3"` + `37063000400`)
pub fn parse_block_group(raw: &str, tract_fips: Option<u64>) -> Option<u64> {
    let s = trim_quotes_and_ws(raw);
    if s.is_empty() {
        return None;
    }

    let (mut s, had_us_prefix) =
        strip_census_geoid_prefix(s, &["040", "050", "140", "750", "860"])?;

    s = strip_float_zero_suffix(s);
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }

    match s.len() {
        12 => {
            let val = s.parse::<u64>().ok()?;
            let st = (val / 10_000_000_000) as u32;
            let cty = (val / 10_000_000) as u32;
            ((1..=72).contains(&st) && (1001..=72_153).contains(&cty)).then_some(val)
        }
        11 if !s.starts_with('0') && !had_us_prefix => {
            let val = s.parse::<u64>().ok()?;
            if tract_fips == Some(val) {
                return None;
            }
            let st = (val / 10_000_000_000) as u32;
            let cty = (val / 10_000_000) as u32;
            (is_valid_1digit_state_fips(st) && (1001..=9999).contains(&cty)).then_some(val)
        }
        1 if !had_us_prefix => {
            let tf = tract_fips?;
            let sub = s.parse::<u64>().ok()?;
            if sub <= 9 {
                Some(tf * 10 + sub)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Parse a US Census Block FIPS code (`u64`, 15 digits `SSCCCTTTTTTBBBB`):
/// - Full 15-digit (`"370630004003001"`, `"010010201001001"`)
/// - 14-digit unpadded integer string for states `01..=09` (`"60371011101001"`, `"10010201001001.0"`)
/// - Census GEOID prefix (`"7500000US370630004003001"`)
/// - `wru`-style 1..=4 digit intra-tract block code combined with `tract_fips` (`"3001"` + `37063000400`)
pub fn parse_block(raw: &str, tract_fips: Option<u64>) -> Option<u64> {
    let s = trim_quotes_and_ws(raw);
    if s.is_empty() {
        return None;
    }

    let (mut s, had_us_prefix) =
        strip_census_geoid_prefix(s, &["040", "050", "140", "150", "860"])?;

    s = strip_float_zero_suffix(s);
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }

    match s.len() {
        15 => {
            let val = s.parse::<u64>().ok()?;
            let st = (val / 10_000_000_000_000) as u32;
            let cty = (val / 10_000_000_000) as u32;
            ((1..=72).contains(&st) && (1001..=72_153).contains(&cty)).then_some(val)
        }
        14 if !s.starts_with('0') && !had_us_prefix => {
            let val = s.parse::<u64>().ok()?;
            let st = (val / 10_000_000_000_000) as u32;
            let cty = (val / 10_000_000_000) as u32;
            (is_valid_1digit_state_fips(st) && (1001..=9999).contains(&cty)).then_some(val)
        }
        1..=4 if !had_us_prefix => {
            let tf = tract_fips?;
            let sub = s.parse::<u64>().ok()?;
            if (1..=9999).contains(&sub) {
                Some(tf * 10_000 + sub)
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

        let t = global_tracts();
        assert!(t.tract_count() > 80_000, "got {} tracts", t.tract_count());

        let p12 = global_p12();
        assert_eq!(p12.state_count(), 53);
        assert_eq!(p12.county_count(), 3221);

        // California (FIPS 06)
        let ca = g.lookup(None, None, Some("CA"), None, None, None).unwrap();
        assert_eq!(ca.level, GeoLevel::State);
        assert_eq!(ca.record.key, 6);
        assert_eq!(ca.record.pop18, 30_827_105);
        assert_eq!(ca.state_fips, Some(6));
        assert_eq!(ca.county_fips, None);
        assert_eq!(ca.formatted_code(), "06");

        // Full state name & numeric FIPS & GEOID
        assert_eq!(
            g.lookup(None, None, Some("North Carolina"), None, None, None)
                .unwrap()
                .record
                .key,
            37
        );
        assert_eq!(
            g.lookup(None, None, Some("06"), None, None, None)
                .unwrap()
                .record
                .key,
            6
        );
        assert_eq!(
            g.lookup(None, None, Some("6.0"), None, None, None)
                .unwrap()
                .record
                .key,
            6
        );
        assert_eq!(
            g.lookup(None, None, Some("0400000US37"), None, None, None)
                .unwrap()
                .record
                .key,
            37
        );
        assert_eq!(
            g.lookup(None, None, Some("District of Columbia"), None, None, None)
                .unwrap()
                .record
                .key,
            11
        );
        assert_eq!(
            g.lookup(None, None, Some("PR"), None, None, None)
                .unwrap()
                .record
                .key,
            72
        );

        // Durham County, NC (37063) & 3-digit intra-state wru-style county ("063" + "NC")
        let durham = g.lookup(None, Some("37063"), None, None, None, None).unwrap();
        assert_eq!(durham.level, GeoLevel::County);
        assert_eq!(durham.record.pop18, 259_565);
        assert_eq!(durham.state_fips, Some(37));
        assert_eq!(durham.county_fips, Some(37063));
        let durham_wru = g
            .lookup(None, Some("063"), Some("NC"), None, None, None)
            .unwrap();
        assert_eq!(durham_wru.level, GeoLevel::County);
        assert_eq!(durham_wru.record.key, 37063);

        // Los Angeles County unpadded integer string ("6037") & GEOID
        let la = g.lookup(None, Some("6037"), None, None, None, None).unwrap();
        assert_eq!(la.record.key, 6037);
        assert_eq!(la.record.pop18, 7_959_791);
        assert_eq!(
            g.lookup(None, Some("0500000US06037"), None, None, None, None)
                .unwrap()
                .record
                .key,
            6037
        );

        // ZCTAs: Cambridge MA ("02138"), ZIP+4, unpadded, Puerto Rico ("00601")
        let harvard = g
            .lookup(Some("02138-1234"), None, None, None, None, None)
            .unwrap();
        assert_eq!(harvard.level, GeoLevel::Zip);
        assert_eq!(harvard.record.key, 2138);
        assert_eq!(harvard.record.pop18, 34_063);
        assert_eq!(harvard.formatted_code(), "02138");

        assert_eq!(
            g.lookup(Some("2138.0"), None, None, None, None, None)
                .unwrap()
                .record
                .key,
            2138
        );
        assert_eq!(
            g.lookup(Some("021381234"), None, None, None, None, None)
                .unwrap()
                .record
                .key,
            2138
        );
        assert_eq!(
            g.lookup(Some("601"), None, None, None, None, None)
                .unwrap()
                .record
                .key,
            601
        );

        // Census Tracts (Alabama unpadded 10-digit & NC wru-style split)
        let al_tract = g
            .lookup(None, None, None, Some("1001020100"), None, None)
            .unwrap();
        assert_eq!(al_tract.level, GeoLevel::Tract);
        assert_eq!(al_tract.formatted_code(), "01001020100");
        assert_eq!(al_tract.state_fips, Some(1));
        assert_eq!(al_tract.county_fips, Some(1001));

        let la_tract = g
            .lookup(None, Some("06037"), None, Some("101110"), None, None)
            .unwrap();
        assert_eq!(la_tract.level, GeoLevel::Tract);
        assert_eq!(la_tract.formatted_code(), "06037101110");
        assert_eq!(la_tract.state_fips, Some(6));
        assert_eq!(la_tract.county_fips, Some(6037));

        // Hierarchical fallback: bad tract -> valid zip -> valid county -> valid state
        let fb_zip = g
            .lookup(
                Some("02138"),
                Some("37063"),
                Some("NC"),
                Some("99999999999"),
                None,
                None,
            )
            .unwrap();
        assert_eq!(fb_zip.level, GeoLevel::Zip);
        assert_eq!(fb_zip.record.key, 2138);
        assert_eq!(fb_zip.county_fips, Some(37063));
        assert_eq!(fb_zip.state_fips, Some(37));

        let fb_county = g
            .lookup(Some("99999"), Some("37063"), Some("NC"), None, None, None)
            .unwrap();
        assert_eq!(fb_county.level, GeoLevel::County);
        assert_eq!(fb_county.record.key, 37063);

        let fb_state = g
            .lookup(Some("00000"), Some("99999"), Some("NC"), None, None, None)
            .unwrap();
        assert_eq!(fb_state.level, GeoLevel::State);
        assert_eq!(fb_state.record.key, 37);

        assert!(g
            .lookup(Some("invalid"), Some("bad"), Some("ZZ"), None, None, None)
            .is_none());
    }

    #[test]
    fn test_p12_likelihood_hierarchy_and_smoothing() {
        let p12 = global_p12();
        assert!(p12.likelihood(Some(37), Some(37063), None, None).is_none());

        let young = p12.likelihood(Some(37), Some(37063), Some(22), Some(Sex::Female)).unwrap();
        let older = p12.likelihood(Some(37), Some(37063), Some(78), Some(Sex::Female)).unwrap();
        assert!(young.iter().all(|&v| v.is_finite() && v >= P12_EPS));
        assert!(older.iter().all(|&v| v.is_finite() && v >= P12_EPS));
        // Hispanic share aged 22 is higher than aged 78, whereas White share aged 78 is higher than aged 22
        assert!(older[0] / older[2] > young[0] / young[2]);

        // National fallback (state=None, county=None) and age-only / sex-only
        let nat_age = p12.likelihood(None, None, Some(29), None).unwrap();
        let nat_sex = p12.likelihood(None, None, None, Some(Sex::Male)).unwrap();
        assert!(nat_age.iter().all(|&v| v.is_finite() && v >= P12_EPS));
        assert!(nat_sex.iter().all(|&v| v.is_finite() && v >= P12_EPS));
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

        // Tract, Block Group, Block parsing
        assert_eq!(parse_tract("1400000US37063000400", None), Some(37_063_000_400));
        assert_eq!(parse_tract("1001020100.0", None), Some(1_001_020_100));
        assert_eq!(parse_tract("004000", Some(37063)), Some(37_063_004_000));
        assert_eq!(parse_tract("1500000US370630004003", None), None);
        assert_eq!(parse_tract("004000", None), None);

        assert_eq!(
            parse_block_group("1500000US370630004003", None),
            Some(370_630_004_003)
        );
        assert_eq!(parse_block_group("60371011101.0", None), Some(60_371_011_101));
        assert_eq!(
            parse_block_group("3", Some(37_063_000_400)),
            Some(370_630_004_003)
        );
        assert_eq!(parse_block_group("01001020100", None), None);
        assert_eq!(parse_block_group("3", None), None);

        assert_eq!(
            parse_block("7500000US370630004003001", None),
            Some(370_630_004_003_001)
        );
        assert_eq!(
            parse_block("60371011101001.0", None),
            Some(60_371_011_101_001)
        );
        assert_eq!(
            parse_block("3001", Some(37_063_000_400)),
            Some(370_630_004_003_001)
        );
        assert_eq!(parse_block("3001", None), None);

        assert_eq!(parse_state_fips("D.C."), Some(11));
        assert_eq!(parse_state_fips("Washington, D.C."), Some(11));
        assert_eq!(parse_state_fips("US-NC"), Some(37));
        assert_eq!(parse_state_fips("NE"), Some(31));
        assert_eq!(parse_state_fips("NA"), None);
        assert_eq!(parse_state_fips("0500000US06037"), None);
        assert_eq!(g.parse_state("03"), None);
    }

    #[test]
    fn test_n2dblk01_synthetic_disk_cache_and_fallback() {
        let tmp_root = std::env::temp_dir().join(format!(
            "name2demo_blk_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_root);
        std::fs::create_dir_all(&tmp_root).unwrap();

        // Write synthetic 37.n2dblk with 1 block group and 1 block in Durham County, NC (37063, tract 000101)
        let bg_key: u64 = 370_630_001_011;
        let blk_key: u64 = 370_630_001_011_001;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(BLK_MAGIC);
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&37u32.to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        // BG: mostly Black
        bytes.extend_from_slice(&bg_key.to_le_bytes());
        bytes.extend_from_slice(&500u32.to_le_bytes());
        for q in [5000u16, 55_000, 3000, 1500] {
            bytes.extend_from_slice(&q.to_le_bytes());
        }
        // Block: mostly White
        bytes.extend_from_slice(&blk_key.to_le_bytes());
        bytes.extend_from_slice(&120u32.to_le_bytes());
        for q in [55_000u16, 5000, 3000, 1500] {
            bytes.extend_from_slice(&q.to_le_bytes());
        }
        std::fs::write(tmp_root.join("37.n2dblk"), &bytes).unwrap();

        set_geo_cache_dir(Some(tmp_root.clone()));
        let g = global_geo();

        let m_blk = g
            .lookup(
                Some("27701"),
                Some("063"),
                Some("NC"),
                Some("000101"),
                Some("1"),
                Some("1001"),
            )
            .unwrap();
        assert_eq!(m_blk.level, GeoLevel::Block);
        assert_eq!(m_blk.formatted_code(), "370630001011001");
        assert_eq!(m_blk.record.pop18, 120);

        let m_bg = g
            .lookup(
                Some("27701"),
                Some("063"),
                Some("NC"),
                Some("000101"),
                Some("1"),
                Some("9999"),
            )
            .unwrap();
        assert_eq!(m_bg.level, GeoLevel::BlockGroup);
        assert_eq!(m_bg.formatted_code(), "370630001011");
        assert_eq!(m_bg.record.pop18, 500);

        // Clearing cache + pointing elsewhere falls back cleanly to Tract
        set_geo_cache_dir(Some(tmp_root.join("missing_dir")));
        let m_trk = g
            .lookup(
                Some("27701"),
                Some("37063"),
                Some("NC"),
                Some("37063000101"),
                Some("370630001011"),
                Some("370630001011001"),
            )
            .unwrap();
        assert_eq!(m_trk.level, GeoLevel::Tract);
        assert_eq!(m_trk.formatted_code(), "37063000101");

        set_geo_cache_dir(None);
        let _ = std::fs::remove_dir_all(&tmp_root);
    }
}
