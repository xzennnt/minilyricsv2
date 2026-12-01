// src/providers/kumpulanlirik.rs
//
// KumpulanLirik — lyrics provider backed by Edwin's curated lyrics repo
// (xzennnt/kumpulan-lirik). One provider, two backends:
//   * remote: https://raw.githubusercontent.com/<repo>/<branch>/lyrics/index.json
//     + one .lrc file per match (public repo, no token needed)
//   * local: a clone of the same repo on disk (config `kumpulanlirik_local_path`),
//     tried first when present (works offline / with a private repo)
//
// Matching is deliberately tolerant: GSMTC metadata from YouTube Music
// differs from LRCLIB metadata in spacing ("Shiawasena Kioku" vs
// "Shiawase na Kioku"), script (kanji vs romaji) and artist separators.
// The index generator (scripts/build-index.py in the lyrics repo) and this
// file normalize keys with the SAME rules — keep them in sync (see
// normalize_key). The returned LRC text itself is never modified.

use crate::config::load_or_create_config;
use crate::dprintln;
use crate::lrc_parser::normalize_romaji_macrons;
use crate::providers::http_debug::http_get_with_debug;
use crate::providers::ttmllib::LyricsResult;
use regex::Regex;
use reqwest::Client;
use serde::Deserialize;
use std::collections::HashSet;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// How long a fetched remote index stays cached in memory.
const INDEX_TTL: Duration = Duration::from_secs(600);

/// Duration tolerance (seconds) between the GSMTC duration and the index.
const DURATION_TOLERANCE_SECS: u64 = 3;

#[derive(Debug, Clone, Deserialize)]
struct KlIndex {
    #[serde(default)]
    version: u32,
    #[serde(default)]
    tracks: Vec<KlTrack>,
}

#[derive(Debug, Clone, Deserialize)]
struct KlTrack {
    file: String,
    #[serde(default)]
    title: String,
    #[serde(default)]
    title_kanji: Option<String>,
    #[serde(default)]
    title_norm: String,
    #[serde(default)]
    title_kanji_norm: Option<String>,
    #[serde(default)]
    artist: String,
    #[serde(default)]
    #[allow(dead_code)]
    artist_norm: String,
    #[serde(default)]
    album: String,
    #[serde(default)]
    duration: u64,
    #[serde(default)]
    lrclib_id: Option<u64>,
}

struct CachedIndex {
    fetched_at: Instant,
    index: Arc<KlIndex>,
}

static INDEX_CACHE: OnceLock<Mutex<Option<CachedIndex>>> = OnceLock::new();

static ARTIST_SEP_RE: OnceLock<Regex> = OnceLock::new();

fn artist_sep_re() -> &'static Regex {
    ARTIST_SEP_RE
        .get_or_init(|| Regex::new(r"(?i)\s*(?:,|&|×|/|feat\.|ft\.|\band\b|\bdan\b)\s*").unwrap())
}

/// Punctuation removed by normalize_key. Must stay identical to
/// NORMALIZE_PUNCT in scripts/build-index.py (lyrics repo).
fn is_removed_punct(c: char) -> bool {
    matches!(
        c,
        '-' | '–'
            | '—'
            | '‐'
            | '〜'
            | '~'
            | '・'
            | '･'
            | '×'
            | '\''
            | '’'
            | '‘'
            | '"'
            | '“'
            | '”'
            | '.'
            | ','
            | '('
            | ')'
            | '「'
            | '」'
            | '『'
            | '』'
            | '｢'
            | '｣'
            | '['
            | ']'
            | '!'
            | '?'
            | ':'
            | ';'
            | '/'
            | '\\'
            | '|'
            | '_'
            | '。'
            | '、'
    )
}

/// Normalize a title/artist string into a match key. Rules (same as the
/// Python index generator):
/// 1. macrons expanded (ō -> ou, ā -> aa, ... via normalize_romaji_macrons)
/// 2. full-width ASCII (ＷＨＩＴＥ, １２３, ～) folded to half-width
/// 3. ALL whitespace removed (this bridges "Shiawasena Kioku" and
///    "Shiawase na Kioku")
/// 4. punctuation removed (see is_removed_punct)
/// 5. Unicode lowercase
///
/// CJK characters pass through unchanged (kanji titles match via the
/// title_kanji variant in the manifest, not transliteration).
pub fn normalize_key(s: &str) -> String {
    let s = normalize_romaji_macrons(s);
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        let c = if ('\u{FF01}'..='\u{FF5E}').contains(&c) {
            char::from_u32(c as u32 - 0xFEE0).unwrap_or(c)
        } else {
            c
        };
        if c.is_whitespace() || is_removed_punct(c) {
            continue;
        }
        out.extend(c.to_lowercase());
    }
    out
}

/// Split an artist string ("A, B & C feat. D") into a set of normalized
/// individual names. Used for duet matching: the GSMTC artist list and the
/// manifest artist list only need to overlap, not match character-for-character.
fn artist_set(s: &str) -> HashSet<String> {
    artist_sep_re()
        .split(s)
        .map(normalize_key)
        .filter(|p| !p.is_empty())
        .collect()
}

struct MatchCandidate<'a> {
    track: &'a KlTrack,
    score: u8,
    dur_diff: u64,
}

/// Find the best matching track in the index for a GSMTC query.
/// Scoring: 100 = title + artist set exactly equal, 90 = title exact and
/// artist sets overlap, 80 = title exact and one side has no artist info,
/// 70 = title exact only. Duration within tolerance is preferred; if no
/// candidate is within tolerance, a lone title match is still accepted.
fn match_track<'a>(
    index: &'a KlIndex,
    title: &str,
    artist: &str,
    duration: Option<u64>,
) -> Option<&'a KlTrack> {
    let title_norm = normalize_key(title);
    if title_norm.is_empty() {
        return None;
    }
    let artist_names = artist_set(artist);

    let mut best: Vec<MatchCandidate<'a>> = Vec::new();
    for track in &index.tracks {
        let track_title_norm = if track.title_norm.is_empty() {
            normalize_key(&track.title)
        } else {
            track.title_norm.clone()
        };
        let track_kanji_norm = track
            .title_kanji_norm
            .as_ref()
            .filter(|s| !s.is_empty())
            .cloned()
            .or_else(|| track.title_kanji.as_ref().map(|k| normalize_key(k)));
        let title_hit = title_norm == track_title_norm
            || track_kanji_norm.as_deref() == Some(title_norm.as_str());
        if !title_hit {
            continue;
        }
        let track_artists = artist_set(&track.artist);
        let score = if artist_names.is_empty() || track_artists.is_empty() {
            80
        } else if artist_names == track_artists {
            100
        } else if !artist_names.is_disjoint(&track_artists) {
            90
        } else {
            70
        };
        let dur_diff = match (duration, track.duration) {
            (Some(given), known) if known > 0 => given.abs_diff(known),
            _ => 0,
        };
        best.push(MatchCandidate {
            track,
            score,
            dur_diff,
        });
    }
    if best.is_empty() {
        return None;
    }
    let within: Vec<&MatchCandidate<'a>> = best
        .iter()
        .filter(|c| c.dur_diff <= DURATION_TOLERANCE_SECS)
        .collect();
    let pool: Vec<&MatchCandidate<'a>> = if within.is_empty() {
        // No candidate within duration tolerance: accept only a lone match.
        if best.len() == 1 {
            best.iter().collect()
        } else {
            return None;
        }
    } else {
        within
    };
    pool.into_iter()
        .max_by(|a, b| {
            a.score
                .cmp(&b.score)
                .then(a.dur_diff.cmp(&b.dur_diff).reverse())
        })
        .map(|c| c.track)
}

/// Strip `[mm:ss.xx]` timestamps, `[tag:...]` headers and inline `<...>`
/// karaoke tags from synced LRC text, leaving plain lines.
fn lrc_to_plain(synced: &str) -> String {
    let mut out: Vec<String> = Vec::new();
    for line in synced.lines() {
        let mut text = line.trim();
        while text.starts_with('[') {
            match text.find(']') {
                Some(end) => text = text[end + 1..].trim_start(),
                None => break,
            }
        }
        let mut cleaned = String::with_capacity(text.len());
        let mut in_tag = false;
        for c in text.chars() {
            match c {
                '<' => in_tag = true,
                '>' => in_tag = false,
                _ if !in_tag => cleaned.push(c),
                _ => {}
            }
        }
        let cleaned = cleaned.trim();
        if !cleaned.is_empty() {
            out.push(cleaned.to_string());
        }
    }
    out.join("\n")
}

fn load_local_index(local_path: &str) -> Option<Arc<KlIndex>> {
    let base = local_path.trim().trim_end_matches(['/', '\\']);
    if base.is_empty() {
        return None;
    }
    let idx_path = format!("{}/lyrics/index.json", base);
    let text = std::fs::read_to_string(&idx_path).ok()?;
    let index: KlIndex = serde_json::from_str(&text).ok()?;
    dprintln!(
        "  ├─ KumpulanLirik local index v{}: {} tracks from {}",
        index.version,
        index.tracks.len(),
        idx_path
    );
    Some(Arc::new(index))
}

fn load_local_lrc(local_path: &str, file: &str) -> Option<String> {
    let base = local_path.trim().trim_end_matches(['/', '\\']);
    if base.is_empty() {
        return None;
    }
    std::fs::read_to_string(format!("{}/{}", base, file)).ok()
}

async fn load_remote_index(client: &Client, repo: &str, branch: &str) -> Option<Arc<KlIndex>> {
    {
        let cache = INDEX_CACHE.get_or_init(|| Mutex::new(None));
        if let Ok(guard) = cache.lock() {
            if let Some(cached) = guard.as_ref() {
                if cached.fetched_at.elapsed() < INDEX_TTL {
                    return Some(cached.index.clone());
                }
            }
        }
    }
    let url = format!(
        "https://raw.githubusercontent.com/{}/{}/lyrics/index.json",
        repo, branch
    );
    let text = http_get_with_debug(client, &url, "KumpulanLirik index")
        .await
        .ok()?;
    let index: KlIndex = serde_json::from_str(&text).ok()?;
    dprintln!(
        "  ├─ KumpulanLirik remote index v{}: {} tracks from {}",
        index.version,
        index.tracks.len(),
        url
    );
    let arc = Arc::new(index);
    if let Ok(mut guard) = INDEX_CACHE.get_or_init(|| Mutex::new(None)).lock() {
        *guard = Some(CachedIndex {
            fetched_at: Instant::now(),
            index: arc.clone(),
        });
    }
    Some(arc)
}

async fn fetch_remote_lrc(client: &Client, repo: &str, branch: &str, file: &str) -> Option<String> {
    let url = format!(
        "https://raw.githubusercontent.com/{}/{}/{}",
        repo, branch, file
    );
    http_get_with_debug(client, &url, "KumpulanLirik")
        .await
        .ok()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IndexSource {
    Local,
    Remote,
}

pub async fn fetch_kumpulanlirik_lyrics(
    client: &Client,
    title: &str,
    artist: &str,
    album: &str,
    duration: Option<u64>,
) -> Result<LyricsResult, Box<dyn std::error::Error + Send + Sync>> {
    // Album is intentionally unused for matching: GSMTC album strings vary
    // too much (full-width tildes, "Original Soundtrack" vs "~encore~").
    let _ = album;

    let cfg = load_or_create_config();
    if !cfg.kumpulanlirik_enabled || cfg.kumpulanlirik_mode.trim().eq_ignore_ascii_case("off") {
        return Err("KumpulanLirik is disabled in config".into());
    }
    let mode = cfg.kumpulanlirik_mode.trim().to_ascii_lowercase();
    let mut use_local = matches!(mode.as_str(), "auto" | "local");
    let mut use_remote = matches!(mode.as_str(), "auto" | "remote");
    if !use_local && !use_remote {
        dprintln!(
            "  ├─ KumpulanLirik ⚠️ unknown mode {:?}, treating as auto",
            cfg.kumpulanlirik_mode
        );
        use_local = true;
        use_remote = true;
    }

    let mut indexes: Vec<(IndexSource, Arc<KlIndex>)> = Vec::new();
    if use_local {
        if let Some(index) = load_local_index(&cfg.kumpulanlirik_local_path) {
            indexes.push((IndexSource::Local, index));
        }
    }
    if use_remote {
        if let Some(index) =
            load_remote_index(client, &cfg.kumpulanlirik_repo, &cfg.kumpulanlirik_branch).await
        {
            indexes.push((IndexSource::Remote, index));
        }
    }
    if indexes.is_empty() {
        return Err(
            "KumpulanLirik: no index available (local path missing and remote unreachable)".into(),
        );
    }

    for (source, index) in &indexes {
        if let Some(track) = match_track(index, title, artist, duration) {
            let synced = match source {
                IndexSource::Local => load_local_lrc(&cfg.kumpulanlirik_local_path, &track.file),
                IndexSource::Remote => {
                    fetch_remote_lrc(
                        client,
                        &cfg.kumpulanlirik_repo,
                        &cfg.kumpulanlirik_branch,
                        &track.file,
                    )
                    .await
                }
            };
            match synced {
                Some(synced) if !synced.trim().is_empty() => {
                    let plain = Some(lrc_to_plain(&synced));
                    dprintln!(
                        "  ├─ KumpulanLirik ✅ {:?} | {} | {} | {} | album: {} | lrclib_id: {:?}",
                        source,
                        track.title,
                        track.artist,
                        track.file,
                        track.album,
                        track.lrclib_id
                    );
                    return Ok(LyricsResult {
                        synced: Some(synced),
                        plain,
                    });
                }
                _ => {
                    dprintln!(
                        "  ├─ KumpulanLirik ⚠️ matched {} but file {} unreadable, trying next source",
                        track.title,
                        track.file
                    );
                    continue;
                }
            }
        }
    }

    Err("No match in kumpulan-lirik".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Small index covering the six metadata traps found on 2026-12-01.
    fn test_index() -> KlIndex {
        serde_json::from_str(
            r#"{
            "version": 1,
            "tracks": [
                {"file": "lyrics/encore/shiawase-na-kioku-encore-gsmtc.lrc", "title": "Shiawasena Kioku", "title_kanji": "幸せな記憶", "title_norm": "shiawasenakioku", "title_kanji_norm": "幸せな記憶", "artist": "Kitahara Haruki", "artist_norm": "kitaharaharuki", "album": "White Album2 Original Soundtrack Encore", "duration": 240, "lrclib_id": null},
                {"file": "lyrics/encore/Answer-Encore.lrc", "title": "Answer", "title_norm": "answer", "artist": "Kitahara Haruki, Ogiso Setsuna", "artist_norm": "kitaharaharukiogisosetsuna", "album": "White Album2 Original Soundtrack Encore", "duration": 295, "lrclib_id": 41358954},
                {"file": "lyrics/encore/Twinkle-Snow-Encore.lrc", "title": "Twinkle Snow", "title_norm": "twinklesnow", "artist": "Setsuna Ogiso", "artist_norm": "setsunaogiso", "album": "White Album2 Original Soundtrack Encore", "duration": 411, "lrclib_id": null},
                {"file": "lyrics/vocal-collection/akujyo.lrc", "title": "Akujyo", "title_kanji": "悪女", "title_norm": "akujyo", "title_kanji_norm": "悪女", "artist": "Setsuna Ogiso", "artist_norm": "setsunaogiso", "album": "TVanime WHITE ALBUM2 VOCAL COLLECTION", "duration": 239, "lrclib_id": 41358881},
                {"file": "lyrics/kazusa/sound-of-destiny-kazusa.lrc", "title": "SOUND OF DESTINY", "title_norm": "soundofdestiny", "artist": "Touma Kazusa", "artist_norm": "toumakazusa", "album": "White Album2 Original Soundtrack Kazusa", "duration": 246, "lrclib_id": 34902692},
                {"file": "lyrics/encore/sayonara-no-koto-encore.lrc", "title": "Sayonara no Koto", "title_kanji": "さよならのこと", "title_norm": "sayonaranokoto", "title_kanji_norm": "さよならのこと", "artist": "Kitahara Haruki, Ogiso Setsuna, Touma Kazusa", "artist_norm": "kitaharaharukiogisosetsunatoumakazusa", "album": "White Album2 Original Soundtrack Encore", "duration": 320, "lrclib_id": 41359238}
            ]
        }"#,
        )
        .unwrap()
    }

    #[test]
    fn test_normalize_key_spaces_and_case() {
        // Trap 2 (1 Dec 2026): GSMTC sends "Shiawasena Kioku" (no space),
        // LRCLIB record is "Shiawase na Kioku" — both must give one key.
        assert_eq!(normalize_key("Shiawasena Kioku"), "shiawasenakioku");
        assert_eq!(normalize_key("Shiawase na Kioku"), "shiawasenakioku");
        assert_eq!(normalize_key("SOUND OF DESTINY"), "soundofdestiny");
        assert_eq!(normalize_key("Twinkle Snow"), "twinklesnow");
    }

    #[test]
    fn test_normalize_key_fullwidth_and_tilde() {
        // Trap 5: full-width tildes / full-width alphanumerics.
        assert_eq!(normalize_key("～kazusa～"), "kazusa");
        assert_eq!(normalize_key("〜encore〜"), "encore");
        assert_eq!(normalize_key("ＷＨＩＴＥ ＡＬＢＵＭ"), "whitealbum");
        assert_eq!(normalize_key("ＷＨＩＴＥ　ＡＬＢＵＭ"), "whitealbum");
    }

    #[test]
    fn test_normalize_key_macrons_and_punct() {
        assert_eq!(normalize_key("Tōkyō"), "toukyou");
        assert_eq!(normalize_key("I'm fallin' in love"), "imfallininlove");
        assert_eq!(
            normalize_key("After All Tsuduru Omoi '13"),
            "afteralltsuduruomoi13"
        );
    }

    #[test]
    fn test_normalize_key_kanji_passthrough() {
        // Trap 1: kanji titles are NOT transliterated here; they match via
        // the title_kanji variant in the manifest.
        assert_eq!(normalize_key("幸せな記憶"), "幸せな記憶");
        assert_eq!(normalize_key("悪女"), "悪女");
        assert_eq!(normalize_key("さよならのこと"), "さよならのこと");
    }

    #[test]
    fn test_artist_set_separators() {
        // Trap 4: duet separators ", " vs " & " vs " and " must give one set.
        let comma = artist_set("Kitahara Haruki, Ogiso Setsuna");
        let amp = artist_set("Kitahara Haruki & Ogiso Setsuna");
        let and = artist_set("Kitahara Haruki and Ogiso Setsuna");
        assert_eq!(comma, amp);
        assert_eq!(comma, and);
        assert!(comma.contains("kitaharaharuki"));
        assert!(comma.contains("ogisosetsuna"));
        assert_eq!(artist_set("Touma Kazusa").len(), 1);
    }

    fn matched_file(title: &str, artist: &str, duration: Option<u64>) -> Option<String> {
        let index = test_index();
        match_track(&index, title, artist, duration).map(|t| t.file.clone())
    }

    #[test]
    fn test_match_gsmtc_title_no_space() {
        assert_eq!(
            matched_file("Shiawasena Kioku", "Kitahara Haruki", Some(240)),
            Some("lyrics/encore/shiawase-na-kioku-encore-gsmtc.lrc".to_string())
        );
    }

    #[test]
    fn test_match_spaced_romaji_title() {
        assert_eq!(
            matched_file("Shiawase na Kioku", "Kitahara Haruki", Some(240)),
            Some("lyrics/encore/shiawase-na-kioku-encore-gsmtc.lrc".to_string())
        );
    }

    #[test]
    fn test_match_kanji_title() {
        assert_eq!(
            matched_file("幸せな記憶", "Kitahara Haruki", Some(240)),
            Some("lyrics/encore/shiawase-na-kioku-encore-gsmtc.lrc".to_string())
        );
    }

    #[test]
    fn test_match_duration_plus_one() {
        // Trap 6: YouTube Music reports 4:01 (241s) for a 240s record.
        assert_eq!(
            matched_file("Shiawasena Kioku", "Kitahara Haruki", Some(241)),
            Some("lyrics/encore/shiawase-na-kioku-encore-gsmtc.lrc".to_string())
        );
    }

    #[test]
    fn test_match_duet_separator_variant() {
        assert_eq!(
            matched_file("Answer", "Kitahara Haruki & Ogiso Setsuna", Some(295)),
            Some("lyrics/encore/Answer-Encore.lrc".to_string())
        );
        assert_eq!(
            matched_file(
                "Sayonara no Koto",
                "Kitahara Haruki & Ogiso Setsuna & Touma Kazusa",
                Some(320)
            ),
            Some("lyrics/encore/sayonara-no-koto-encore.lrc".to_string())
        );
    }

    #[test]
    fn test_match_kanji_title_and_kanji_artist() {
        // Trap 3: title 悪女 + artist 小木曽雪菜 (kanji) — title matches via
        // the kanji variant even though the artist set is disjoint.
        assert_eq!(
            matched_file("悪女", "小木曽雪菜", Some(239)),
            Some("lyrics/vocal-collection/akujyo.lrc".to_string())
        );
    }

    #[test]
    fn test_match_no_false_positive() {
        assert_eq!(
            matched_file("Koi no Youna", "Touma Kazusa", Some(283)),
            None
        );
        assert_eq!(matched_file("", "Kitahara Haruki", Some(240)), None);
    }

    #[test]
    fn test_lrc_to_plain() {
        let synced = "[ti:Shiawasena Kioku]\n[ar:Kitahara Haruki]\n[00:20.29] どれくらいの月日が過ぎれば\n[00:25.83] この記憶忘れてしまうことができるだろうか\n";
        assert_eq!(
            lrc_to_plain(synced),
            "どれくらいの月日が過ぎれば\nこの記憶忘れてしまうことができるだろうか"
        );
    }
}
