#![cfg_attr(target_os = "linux", allow(dead_code, unused_variables))]
//! Vocabulary dictionary store (phrase hit-counting) plus the vocab-preset
//! JSON file accessors.

use std::path::PathBuf;

use anyhow::{anyhow, Context, Result};
use chrono::Utc;
use parking_lot::Mutex;
use uuid::Uuid;

use super::{atomic_write, data_dir, ensure_dir, read_or_default};
use crate::types::{DictionaryEntry, VocabPresetStore, VOCAB_SOURCE_LEARNED};

/// 自动学习词条的数量上限。超出后按「先淘汰没命中过的、最旧的」回收。
///
/// 之所以要设上限：火山引擎热词硬上限 `HOTWORD_CAP = 80`（`asr/volcengine.rs`），
/// Whisper 有 `PROMPT_CHAR_BUDGET` —— 词表无限增长只会稀释真正有用的词。
const MAX_LEARNED_ENTRIES: usize = 200;

/// 单条自动学习词的字符上限。LLM 判定理论上只该返回一个词，这是防它返回整句话
/// 把词表污染掉的兜底。
const MAX_LEARNED_PHRASE_CHARS: usize = 40;

/// 与 Swift `Sources/OpenLessPersistence/DictionaryStore.swift` 同名，
/// 让旧版词汇表在升级后无缝继承。**不要**改成 `vocab.json`，会丢用户数据。
const VOCAB_FILE: &str = "dictionary.json";
const VOCAB_PRESETS_FILE: &str = "vocab-presets.json";

pub struct DictionaryStore {
    path: PathBuf,
    lock: Mutex<()>,
}

impl DictionaryStore {
    pub fn new() -> Result<Self> {
        let dir = data_dir()?;
        ensure_dir(&dir)?;
        Ok(Self {
            path: dir.join(VOCAB_FILE),
            lock: Mutex::new(()),
        })
    }

    /// 降级实例：data_dir 不可用时使用临时路径，读写会安静地失败或返回空。
    pub(crate) fn new_fallback() -> Self {
        Self {
            path: std::env::temp_dir().join("openless_vocab_fallback.json"),
            lock: Mutex::new(()),
        }
    }

    /// 测试专用：指定存储路径，避免测试写进用户真实的
    /// `~/Library/Application Support/OpenLess/dictionary.json`。
    #[cfg(test)]
    fn new_at(path: PathBuf) -> Self {
        Self {
            path,
            lock: Mutex::new(()),
        }
    }

    pub fn list(&self) -> Result<Vec<DictionaryEntry>> {
        let _guard = self.lock.lock();
        self.read_locked()
    }

    pub fn add(&self, phrase: String, note: Option<String>) -> Result<DictionaryEntry> {
        let _guard = self.lock.lock();
        let mut entries = self.read_locked()?;
        let entry = DictionaryEntry {
            id: Uuid::new_v4().to_string(),
            phrase,
            note,
            enabled: true,
            hits: 0,
            created_at: Utc::now().to_rfc3339(),
            source: None,
        };
        entries.insert(0, entry.clone());
        self.write_locked(&entries)?;
        Ok(entry)
    }

    /// 编辑追踪学到一个新词时调用。与 `add` 的差别全部是刻意的：
    ///
    /// - **大小写不敏感查重**。`add` 完全不查重（`applySelectedPresets` 在前端自己
    ///   做），自动路径没有前端把关，必须自己来。
    /// - **追加到末尾**，不是 `insert(0)`。热词在 ASR 侧是先到先得截断的
    ///   （`HOTWORD_CAP` / `PROMPT_CHAR_BUDGET`），自动学的词插在最前会挤掉用户
    ///   手动添加的词——那会直接表现为「我加的词突然不生效了」。
    /// - **命中上限时回收**旧的 learned 词条。
    ///
    /// 返回 `Ok(None)` 表示没有写入（词已存在 / 为空 / 过长），这不是错误：调用方
    /// 据此决定要不要弹提示。已存在的同名词条**不会**被重新启用——用户手动禁用
    /// 过的词，不该被自动流程掀回来。
    pub fn learn(&self, phrase: String) -> Result<Option<DictionaryEntry>> {
        let phrase = phrase.trim().to_string();
        if phrase.is_empty() || phrase.chars().count() > MAX_LEARNED_PHRASE_CHARS {
            return Ok(None);
        }
        let _guard = self.lock.lock();
        let mut entries = self.read_locked()?;

        let needle = phrase.to_lowercase();
        if entries
            .iter()
            .any(|e| e.phrase.trim().to_lowercase() == needle)
        {
            return Ok(None);
        }

        let learned_count = entries
            .iter()
            .filter(|e| e.source.as_deref() == Some(VOCAB_SOURCE_LEARNED))
            .count();
        if learned_count >= MAX_LEARNED_ENTRIES {
            if let Some(pos) = evict_candidate_index(&entries) {
                entries.remove(pos);
            }
        }

        let entry = DictionaryEntry {
            id: Uuid::new_v4().to_string(),
            phrase,
            note: None,
            enabled: true,
            hits: 0,
            created_at: Utc::now().to_rfc3339(),
            source: Some(VOCAB_SOURCE_LEARNED.to_string()),
        };
        entries.push(entry.clone());
        self.write_locked(&entries)?;
        Ok(Some(entry))
    }

    pub fn remove(&self, id: &str) -> Result<()> {
        let _guard = self.lock.lock();
        let mut entries = self.read_locked()?;
        let before = entries.len();
        entries.retain(|e| e.id != id);
        if entries.len() == before {
            return Ok(());
        }
        self.write_locked(&entries)
    }

    pub fn set_enabled(&self, id: &str, enabled: bool) -> Result<()> {
        let _guard = self.lock.lock();
        let mut entries = self.read_locked()?;
        let mut found = false;
        for entry in entries.iter_mut() {
            if entry.id == id {
                entry.enabled = enabled;
                found = true;
                break;
            }
        }
        if !found {
            return Err(anyhow!("dictionary entry {} not found", id));
        }
        self.write_locked(&entries)
    }

    /// 扫描一段最终文本，对每个 enabled 词条按出现次数累加 `hits`。
    ///
    /// 匹配是大小写不敏感的子串扫描：「Hello hello HELLO」算 3 次。
    /// 返回本次累加的总命中数，方便调用方记录到 history.dictionary_entry_count。
    pub fn record_hits(&self, text: &str) -> Result<u64> {
        if text.is_empty() {
            return Ok(0);
        }
        let _guard = self.lock.lock();
        let mut entries = self.read_locked()?;
        if entries.is_empty() {
            return Ok(0);
        }
        let haystack = text.to_lowercase();
        let mut total: u64 = 0;
        let mut changed = false;
        for entry in entries.iter_mut() {
            if !entry.enabled {
                continue;
            }
            let needle = entry.phrase.trim().to_lowercase();
            if needle.is_empty() {
                continue;
            }
            let count = count_occurrences(&haystack, &needle);
            if count > 0 {
                entry.hits = entry.hits.saturating_add(count);
                total = total.saturating_add(count);
                changed = true;
            }
        }
        if changed {
            self.write_locked(&entries)?;
        }
        Ok(total)
    }

    fn read_locked(&self) -> Result<Vec<DictionaryEntry>> {
        read_or_default::<Vec<DictionaryEntry>>(&self.path)
    }

    fn write_locked(&self, entries: &[DictionaryEntry]) -> Result<()> {
        let json = serde_json::to_vec_pretty(entries).context("encode vocab failed")?;
        atomic_write(&self.path, &json)
    }
}

/// 选一条最该被回收的 learned 词条：先看没命中过的（`hits` 小），同 hits 再看最旧的。
/// 只在 learned 词条里挑——手动添加和预设拷贝进来的词永远不动。
fn evict_candidate_index(entries: &[DictionaryEntry]) -> Option<usize> {
    entries
        .iter()
        .enumerate()
        .filter(|(_, e)| e.source.as_deref() == Some(VOCAB_SOURCE_LEARNED))
        .min_by(|(_, a), (_, b)| {
            a.hits
                .cmp(&b.hits)
                .then_with(|| a.created_at.cmp(&b.created_at))
        })
        .map(|(i, _)| i)
}

/// 统计 `needle` 在 `haystack` 中的非重叠出现次数。两侧调用前都应已转小写。
fn count_occurrences(haystack: &str, needle: &str) -> u64 {
    if needle.is_empty() || haystack.len() < needle.len() {
        return 0;
    }
    let mut count: u64 = 0;
    let mut start = 0usize;
    while let Some(pos) = haystack[start..].find(needle) {
        count = count.saturating_add(1);
        start = start + pos + needle.len();
        if start >= haystack.len() {
            break;
        }
    }
    count
}

pub fn list_vocab_presets() -> Result<VocabPresetStore> {
    let dir = data_dir()?;
    ensure_dir(&dir)?;
    read_or_default::<VocabPresetStore>(&dir.join(VOCAB_PRESETS_FILE))
}

pub fn save_vocab_presets(store: &VocabPresetStore) -> Result<()> {
    let dir = data_dir()?;
    ensure_dir(&dir)?;
    let path = dir.join(VOCAB_PRESETS_FILE);
    let json = serde_json::to_vec_pretty(store).context("encode vocab presets failed")?;
    atomic_write(&path, &json)
}

#[cfg(test)]
mod tests {
    use super::{
        list_vocab_presets, save_vocab_presets, DictionaryStore, MAX_LEARNED_PHRASE_CHARS,
    };
    use crate::types::{DictionaryEntry, VocabPreset, VocabPresetStore, VOCAB_SOURCE_LEARNED};
    use std::fs;
    use std::path::PathBuf;

    fn temp_store() -> (DictionaryStore, PathBuf) {
        let path = std::env::temp_dir().join(format!("openless-vocab-{}.json", uuid::Uuid::new_v4()));
        (DictionaryStore::new_at(path.clone()), path)
    }

    #[test]
    fn learn_appends_to_end_so_it_never_evicts_manual_hotwords() {
        let (store, path) = temp_store();
        store.add("手动词".into(), None).expect("add");
        store.learn("Claude Code".into()).expect("learn");
        let entries = store.list().expect("list");
        // 手动词必须仍排在前面 —— ASR 侧热词是先到先得截断的。
        assert_eq!(entries[0].phrase, "手动词");
        assert_eq!(entries[1].phrase, "Claude Code");
        assert_eq!(entries[1].source.as_deref(), Some(VOCAB_SOURCE_LEARNED));
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn learn_dedupes_case_insensitively_and_leaves_disabled_entries_alone() {
        let (store, path) = temp_store();
        let existing = store.add("Claude Code".into(), None).expect("add");
        store.set_enabled(&existing.id, false).expect("disable");

        assert!(store.learn("claude code".into()).expect("learn").is_none());

        let entries = store.list().expect("list");
        assert_eq!(entries.len(), 1);
        // 用户主动禁用过的词不该被自动流程重新启用。
        assert!(!entries[0].enabled);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn learn_rejects_empty_and_overlong_phrases() {
        let (store, path) = temp_store();
        assert!(store.learn("   ".into()).expect("learn").is_none());
        let overlong = "词".repeat(MAX_LEARNED_PHRASE_CHARS + 1);
        assert!(store.learn(overlong).expect("learn").is_none());
        assert!(store.list().expect("list").is_empty());
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn evict_candidate_prefers_unused_then_oldest_and_never_manual_entries() {
        let manual = DictionaryEntry {
            id: "m".into(),
            phrase: "手动".into(),
            note: None,
            enabled: true,
            hits: 0,
            created_at: "2020-01-01T00:00:00+00:00".into(),
            source: None,
        };
        let learned_used = DictionaryEntry {
            id: "a".into(),
            phrase: "用过的".into(),
            note: None,
            enabled: true,
            hits: 5,
            created_at: "2020-01-01T00:00:00+00:00".into(),
            source: Some(VOCAB_SOURCE_LEARNED.into()),
        };
        let learned_old_unused = DictionaryEntry {
            id: "b".into(),
            phrase: "没用过的旧词".into(),
            note: None,
            enabled: true,
            hits: 0,
            created_at: "2021-01-01T00:00:00+00:00".into(),
            source: Some(VOCAB_SOURCE_LEARNED.into()),
        };
        let learned_new_unused = DictionaryEntry {
            id: "c".into(),
            phrase: "没用过的新词".into(),
            note: None,
            enabled: true,
            hits: 0,
            created_at: "2022-01-01T00:00:00+00:00".into(),
            source: Some(VOCAB_SOURCE_LEARNED.into()),
        };
        let entries = vec![
            manual,
            learned_used,
            learned_old_unused.clone(),
            learned_new_unused,
        ];
        let idx = super::evict_candidate_index(&entries).expect("candidate");
        assert_eq!(entries[idx].id, learned_old_unused.id);
    }

    #[test]
    fn legacy_dictionary_json_without_source_still_deserializes() {
        let (store, path) = temp_store();
        // 老版本写出的文件没有 source 字段。
        fs::write(
            &path,
            r#"[{"id":"1","phrase":"旧词","enabled":true,"hits":3,"createdAt":"2024-01-01T00:00:00+00:00"}]"#,
        )
        .expect("seed legacy file");
        let entries = store.list().expect("list");
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].phrase, "旧词");
        assert_eq!(entries[0].source, None);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn vocab_presets_roundtrip_json_file() {
        let tmp: PathBuf =
            std::env::temp_dir().join(format!("openless-test-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&tmp).expect("create temp dir");
        // Linux path helper uses XDG_DATA_HOME first.
        unsafe {
            std::env::set_var("XDG_DATA_HOME", &tmp);
        }
        let store = VocabPresetStore {
            custom: vec![VocabPreset {
                id: "test".into(),
                name: "测试".into(),
                phrases: vec!["PR".into(), "CI".into()],
            }],
            overrides: vec![],
            disabled_builtin_preset_ids: vec!["chef".into()],
        };
        save_vocab_presets(&store).expect("save presets");
        let loaded = list_vocab_presets().expect("list presets");
        assert_eq!(loaded.custom.len(), 1);
        assert_eq!(loaded.custom[0].id, "test");
        assert_eq!(
            loaded.custom[0].phrases,
            vec!["PR".to_string(), "CI".to_string()]
        );
        assert_eq!(loaded.disabled_builtin_preset_ids, vec!["chef".to_string()]);
        let _ = fs::remove_dir_all(&tmp);
    }
}
